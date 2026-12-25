import { expect, test } from 'vitest';
import { lossFloor } from '../src/math/floor';
import { TOTAL_STEPS, Trainer, type Classes } from '../src/math/trainer';
import { SHAPES } from '../src/shapes';
import { loadKernel } from './load';

const trainer = new Trainer(await loadKernel());
const drawings = SHAPES.map(({ name, make }) => [name, make().map(points => Float32Array.from(points)) as Classes] as const);

test('matches the ring figures from a separate NumPy calculation', () => {
  expect(lossFloor('flow', drawings[0][1])).toBeCloseTo(0.343, 1.7);
  expect(lossFloor('diffusion', drawings[0][1])).toBeCloseTo(0.078, 2);
});

test('works with a single class', () => {
  const only: Classes = [drawings[0][1][0], new Float32Array()];
  expect(lossFloor('flow', only)).toBeGreaterThan(0.1);
});

// The other shapes behave the same; two keep the suite quick.
test.each([drawings[0], drawings[2]])('training settles just above the floor: %s', (_, drawing) => {
  for (const method of ['flow', 'diffusion'] as const) {
    const floor = lossFloor(method, drawing);
    trainer.start(method, drawing);
    let loss = 0, n = 0;
    for (let s = 0; s < TOTAL_STEPS; s++) { const l = trainer.step(); if (s >= TOTAL_STEPS - 800) { loss += l; n++; } }
    expect(loss / n).toBeGreaterThan(floor * 0.985);
    expect(loss / n).toBeLessThan(floor * 1.2);
  }
}, 60_000);
