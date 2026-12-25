import { expect, test } from 'vitest';
import { PARAMETERS } from '../src/math/network';
import { randn } from '../src/math/random';
import { BATCH, Trainer } from '../src/math/trainer';
import { loadKernel } from './load';

const kernel = await loadKernel();

test.each(['flow', 'diffusion'] as const)('%s gradients match finite differences', method => {
  const trainer = new Trainer(kernel), { network, target } = trainer;
  const cloud = () => Float32Array.from({ length: 200 }, () => randn() * 0.3);
  trainer.start(method, [cloud(), cloud()]);
  trainer.batch();
  const loss = () => { network.forward(BATCH, true); return network.backward(target); };
  loss();
  const gradient = network.gradient.slice();
  let error = 0, size = 0;
  for (let n = 0; n < 200; n++) {
    const i = Math.random() * PARAMETERS | 0, kept = network.weights[i], h = 1e-2;
    network.weights[i] = kept + h; const above = loss();
    network.weights[i] = kept - h; const below = loss();
    network.weights[i] = kept;
    const numeric = (above - below) / (2 * h);
    error += (numeric - gradient[i]) ** 2;
    size += numeric ** 2;
  }
  expect(Math.sqrt(error / size)).toBeLessThan(2e-3);
});
