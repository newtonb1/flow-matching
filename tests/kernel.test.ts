import { expect, test } from 'vitest';
import type { Shared } from '../src/math/kernel';
import { randn } from '../src/math/random';
import { loadKernel } from './load';

const kernel = await loadKernel();
const random = (n: number): Shared => { const a = kernel.allocate(n); for (let i = 0; i < n; i++) a[i] = randn(); return a; };
const worst = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let most = 0;
  for (let i = 0; i < a.length; i++) most = Math.max(most, Math.abs(a[i] - b[i]));
  return most;
};

test.each([[5, 28, 64], [7, 64, 64], [9, 64, 2], [3, 6, 37]])('matmul %i x %i x %i matches plain loops', (rows, inner, cols) => {
  const a = random(rows * inner), b = random(inner * cols), bias = random(cols), out = kernel.allocate(rows * cols);
  kernel.fn.matmul(a.byteOffset, inner * 4, 4, b.byteOffset, bias.byteOffset, out.byteOffset, rows, inner, cols);
  const expected = Array.from({ length: rows * cols }, (_, i) => {
    let sum = bias[i % cols];
    for (let s = 0; s < inner; s++) sum += a[Math.floor(i / cols) * inner + s] * b[s * cols + i % cols];
    return sum;
  });
  expect(worst(out, expected)).toBeLessThan(1e-4);
});

test('matmul can read its left side transposed', () => {
  const a = random(9 * 6), b = random(9 * 64), out = kernel.allocate(6 * 64);
  kernel.fn.matmul(a.byteOffset, 4, 6 * 4, b.byteOffset, 0, out.byteOffset, 6, 9, 64);
  const expected = Array.from({ length: 6 * 64 }, (_, i) => {
    let sum = 0;
    for (let s = 0; s < 9; s++) sum += a[s * 6 + Math.floor(i / 64)] * b[s * 64 + i % 64];
    return sum;
  });
  expect(worst(out, expected)).toBeLessThan(1e-4);
});

test('silu and its slope match Math.exp, including far from zero', () => {
  const z = kernel.allocate(2048), slope = kernel.allocate(2048);
  for (let i = 0; i < z.length; i++) z[i] = (i / 1024 - 1) * 30;
  z[0] = -200; z[2047] = 200;
  const input = Float64Array.from(z);
  kernel.fn.silu(z.byteOffset, slope.byteOffset, z.length);
  const s = (x: number) => 1 / (1 + Math.exp(-x));
  expect(worst(z, input.map(x => x * s(x)))).toBeLessThan(2e-5);
  expect(worst(slope, input.map(x => s(x) * (1 + x * (1 - s(x)))))).toBeLessThan(2e-5);
});
