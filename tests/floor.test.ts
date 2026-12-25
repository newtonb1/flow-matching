import { expect, test } from 'vitest';
import { lossFloor } from '../src/math/floor';
import { TOTAL_STEPS, Trainer, type Classes } from '../src/math/trainer';
import { SHAPES } from '../src/shapes';
import { loadKernel } from './load';

const trainer = new Trainer(await loadKernel());
const draw = (shape: number) => SHAPES[shape].make().map(points => Float32Array.from(points)) as Classes;
const drawings = SHAPES.map(({ name }, i) => [name, draw(i)] as const);

/** One estimate is off by about 1%, so average several. */
const average = (estimate: () => number) => Array.from({ length: 8 }, estimate).reduce((a, b) => a + b) / 8;

test('matches the ring figures from a separate NumPy calculation', () => {
  // it averages the squared error of the best possible answer, 0.348 ± 0.001 and 0.0812 ± 0.0004
  expect(Math.abs(average(() => lossFloor('flow', draw(0))) - 0.348)).toBeLessThan(0.007);
  expect(Math.abs(average(() => lossFloor('diffusion', draw(0))) - 0.0812)).toBeLessThan(0.0025);
});

test('works with a single class', () => {
  const only: Classes = [drawings[0][1][0], new Float32Array()];
  expect(lossFloor('flow', only)).toBeGreaterThan(0.1);
});

// The other shapes behave the same; two keep the suite quick.
test.each([drawings[0], drawings[2]])('training settles just above the floor: %s', (_, drawing) => {
  for (const method of ['flow', 'diffusion'] as const) {
    const floor = average(() => lossFloor(method, drawing));
    trainer.start(method, drawing);
    let loss = 0, n = 0;
    for (let s = 0; s < TOTAL_STEPS; s++) { const l = trainer.step(); if (s >= TOTAL_STEPS - 800) { loss += l; n++; } }
    expect(loss / n).toBeGreaterThan(floor * 0.985);
    expect(loss / n).toBeLessThan(floor * 1.2);
  }
}, 60_000);
