import { expect, test } from 'vitest';
import { alphaBar, blend, flowTime, timestep, TIMESTEPS } from '../src/math/schedule';

test('diffusion ends as almost pure noise', () => {
  expect(alphaBar[0]).toBe(1);
  expect(alphaBar[TIMESTEPS]).toBeLessThan(1e-4);
});

test.each([4, 6, 8, 10, 14, 20, 30, 50])('%i sampling steps never repeat a timestep', steps => {
  const visited = Array.from({ length: steps + 1 }, (_, s) => timestep(s / steps));
  expect(visited[0]).toBe(TIMESTEPS);
  expect(visited[steps]).toBe(0);
  for (let s = 0; s < steps; s++) expect(visited[s]).toBeGreaterThan(visited[s + 1]);
});

test('both methods go from noise to signal', () => {
  expect(flowTime(0)).toBe(0);
  expect(flowTime(1)).toBe(1);
  for (const method of ['flow', 'diffusion'] as const) {
    expect(blend(method, 0)[0]).toBeLessThan(0.01);
    expect(blend(method, 1)).toEqual([1, 0]);
  }
});
