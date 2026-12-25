// What the page and its workers say to each other.
import type { SampleRequest } from './math/sampler';
import type { Method } from './math/schedule';
import type { Classes } from './math/trainer';

export type ToWorker =
  | { type: 'train'; run: number; method: Method; data: Classes }
  | { type: 'pause' }
  | { type: 'resume' }
  | { type: 'sample'; request: SampleRequest }
  | { type: 'floor'; method: Method; data: Classes };

export interface Progress {
  type: 'progress';
  run: number;
  step: number;
  /** Smoothed loss, now and at each point recorded since the last message. */
  loss: number;
  curve: [step: number, loss: number][];
  secondsLeft: number;
  weights: Float32Array<ArrayBuffer>;
}

export type FromWorker = Progress | { type: 'sampled'; path: Float32Array<ArrayBuffer> } | { type: 'floor'; loss: number };
