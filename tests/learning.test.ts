// Trains both methods for real and checks what the demo claims about them.
import { beforeAll, describe, expect, test } from 'vitest';
import { seededNormals } from '../src/math/random';
import { ParticleSampler, PARTICLES } from '../src/math/sampler';
import type { Method, Sampler } from '../src/math/schedule';
import { TOTAL_STEPS, Trainer } from '../src/math/trainer';
import { Target } from '../src/scoring';
import { SHAPES } from '../src/shapes';
import { loadKernel } from './load';

const drawing = SHAPES[0].make();                        // ring (A) around a blob (B)
const target = new Target(drawing);
const noise = seededNormals(20240611, PARTICLES * 2);
const weights = {} as Record<Method, Float32Array>;
let sampler: ParticleSampler;

function score(method: Sampler, { steps = 50, guidance = 1, mix = 0 } = {}) {
  const path = sampler.run({ weights: weights[method === 'euler' ? 'flow' : 'diffusion'], noise, offset: 0, sampler: method, steps, guidance, mix });
  return target.score(path.subarray(path.length - PARTICLES * 2));
}

beforeAll(async () => {
  const kernel = await loadKernel(), trainer = new Trainer(kernel);
  sampler = new ParticleSampler(kernel);
  for (const method of ['flow', 'diffusion'] as const) {
    trainer.start(method, [Float32Array.from(drawing[0]), Float32Array.from(drawing[1])]);
    for (let s = 0; s < TOTAL_STEPS; s++) trainer.step();
    weights[method] = trainer.network.averaged();
  }
}, 180_000);

describe.each(['euler', 'ddpm', 'ddim'] as const)('%s', method => {
  test('lands on the requested class', () => {
    expect(score(method).on[0]).toBeGreaterThan(0.93);
    expect(score(method, { mix: 1 }).on[1]).toBeGreaterThan(0.93);
  });
  test('ignores the class at w = 0', () => {
    const { on } = score(method, { guidance: 0 });
    expect(on[0]).toBeGreaterThan(0.15);                 // DDPM lands on the ring least often, 27% to 43% of the time
    expect(on[1]).toBeGreaterThan(0.15);
  });
  test('stays on the class under guidance, but covers less of it', () => {
    const plain = score(method, { mix: 1 }), pushed = score(method, { mix: 1, guidance: 3 });
    expect(pushed.on[1]).toBeGreaterThan(0.95);
    expect(pushed.match[1]!).toBeLessThan(plain.match[1]!);        // by 0.04 to 0.55, depending on the run
  });
  test('is distorted by heavy guidance', () => {
    expect(score(method, { guidance: 5 }).match[0]!).toBeLessThan(score(method).match[0]! - 0.03);
  });
});

test('flow matching holds up better with 6 steps', () => {
  const flow = score('euler', { steps: 6 }).on[0];
  expect(flow).toBeGreaterThan(0.8);
  expect(flow).toBeGreaterThan(score('ddpm', { steps: 6 }).on[0] + 0.2);
});
