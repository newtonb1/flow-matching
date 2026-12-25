import { expect, test } from 'vitest';
import { SPEED_STEPS, stepsToReach } from '../src/ui/speed';

test('finds the fewest steps that hold a given match', () => {
  expect(SPEED_STEPS).toEqual([50, 30, 20, 14, 10, 8, 6, 4]);
  expect(stepsToReach(0.8, [0.95, 0.94, 0.9, 0.85, 0.79, 0.7, 0.5, 0.3])).toBe(14);
  expect(stepsToReach(0.8, [0.95, 0.94, 0.75, 0.85, 0.5, 0.4, 0.3, 0.2])).toBe(30);    // a dip ends the run
  expect(stepsToReach(0.99, [0.95, 0.94, 0.9, 0.85, 0.79, 0.7, 0.5, 0.3])).toBeNull();
});
