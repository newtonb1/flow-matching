import type { Kernel } from './kernel';
import { Network } from './network';
import { randn } from './random';
import { alphaBar, TIMESTEPS, type Method } from './schedule';

export const TOTAL_STEPS = 6000;
export const BATCH = 256;
const LEARNING_RATE = 1e-2;
const AVERAGE_DECAY = 0.995;
/** How often the class is hidden in training, so that guidance has an unconditional model to push away from. */
export const HIDE_CLASS = 0.1;

/** Points of each class, as x, y, x, y, … */
export type Classes = [Float32Array, Float32Array];

export class Trainer {
  readonly network: Network;
  readonly target = new Float32Array(BATCH * 2);
  steps = 0;
  private method: Method = 'flow';
  private data: Classes = [new Float32Array(), new Float32Array()];
  private present: number[] = [];

  constructor(kernel: Kernel) {
    this.network = new Network(kernel, BATCH, true);
  }

  start(method: Method, data: Classes): void {
    this.method = method;
    this.data = data;
    this.present = [0, 1].filter(c => data[c].length > 0);
    this.steps = 0;
    this.network.initialize();
  }

  /** Draws a batch. This is the only place where training the two methods differs. */
  batch(): void {
    const { network, target } = this;
    for (let i = 0; i < BATCH; i++) {
      const c = this.present[Math.random() * this.present.length | 0];
      const points = this.data[c];
      const j = (Math.random() * (points.length / 2) | 0) * 2;
      const x = points[j], y = points[j + 1];         // a drawn point
      const ex = randn(), ey = randn();               // a noise point

      if (this.method === 'flow') {
        // Stand somewhere on the straight line from noise to data; learn the velocity along it.
        const t = Math.random();
        network.encode(i, t * x + (1 - t) * ex, t * y + (1 - t) * ey, t);
        target[i * 2] = x - ex;
        target[i * 2 + 1] = y - ey;
      } else {
        // Noise the data by k diffusion steps at once; learn which noise was added.
        const k = 1 + (Math.random() * TIMESTEPS | 0);
        const signal = Math.sqrt(alphaBar[k]), noise = Math.sqrt(1 - alphaBar[k]);
        network.encode(i, signal * x + noise * ex, signal * y + noise * ey, k / TIMESTEPS);
        target[i * 2] = ex;
        target[i * 2 + 1] = ey;
      }

      const hidden = Math.random() < HIDE_CLASS;
      network.setClass(i, +(!hidden && c === 0), +(!hidden && c === 1), +hidden);
    }
  }

  /** One batch and one weight update. Returns the batch loss. */
  step(): number {
    this.batch();
    this.network.forward(BATCH, true);
    const loss = this.network.backward(this.target);
    const rate = LEARNING_RATE * 0.5 * (1 + Math.cos(Math.PI * this.steps / TOTAL_STEPS));
    this.steps++;
    this.network.update(this.steps, rate, Math.min(AVERAGE_DECAY, this.steps / (this.steps + 9)));
    return loss;
  }
}
