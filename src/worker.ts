// Runs off the page's thread. One worker trains each model; a few more draw samples.
import { lossFloor } from './math/floor';
import { Kernel } from './math/kernel';
import kernelUrl from './math/kernel.wasm?url';
import { ParticleSampler } from './math/sampler';
import { TOTAL_STEPS, Trainer } from './math/trainer';
import type { FromWorker, ToWorker } from './messages';

/**
 * Training could finish in a few seconds, but most of what there is to see happens in the first few
 * hundred steps. So steps are released along a curve that starts slowly. This also keeps the two
 * models on the same step. A machine too slow for the curve simply runs flat out.
 */
const PACE_SECONDS = 12;
const allowedSteps = (seconds: number) => Math.min(TOTAL_STEPS, Math.ceil(TOTAL_STEPS * (seconds / PACE_SECONDS) ** 2));

const kernel = fetch(kernelUrl).then(r => r.arrayBuffer()).then(bytes => Kernel.load(bytes));
const send = (message: FromWorker, transfer: Transferable[] = []) => postMessage(message, { transfer });

let trainer: Trainer | undefined;
let sampler: ParticleSampler | undefined;
let timer = 0;
let run = 0, loss = 0, watched = 0, computed = 0, resumedAt = 0;

function slice(): void {
  const began = performance.now(), curve: [number, number][] = [];
  const seconds = watched + (began - resumedAt) / 1000;
  const allowed = allowedSteps(seconds);
  while (trainer!.steps < allowed && performance.now() - began < 50) {
    const batchLoss = trainer!.step(), step = trainer!.steps;
    loss = step === 1 ? batchLoss : 0.99 * loss + 0.01 * batchLoss;
    if (step === 1 || step % 20 === 0) curve.push([step, loss]);
  }
  const ended = performance.now(), step = trainer!.steps;
  computed += (ended - began) / 1000;
  const weights = trainer!.network.averaged();
  const secondsLeft = Math.max(PACE_SECONDS - seconds, (TOTAL_STEPS - step) * computed / step);
  send({ type: 'progress', run, step, loss, curve, secondsLeft, weights }, [weights.buffer]);
  if (step < TOTAL_STEPS) timer = self.setTimeout(slice, step < allowed ? 0 : 50);
}

// A failure inside an async handler never reaches the page on its own; this passes it to worker.onerror.
self.onunhandledrejection = e => reportError(e.reason);

self.onmessage = async ({ data: message }: MessageEvent<ToWorker>) => {
  if (message.type === 'floor') {
    send({ type: 'floor', loss: lossFloor(message.method, message.data) });
    return;
  }
  const k = await kernel;
  if (message.type === 'sample') {
    sampler ??= new ParticleSampler(k);
    const path = sampler.run(message.request);
    send({ type: 'sampled', path }, [path.buffer]);
    return;
  }
  clearTimeout(timer);
  if (message.type === 'train') {
    trainer ??= new Trainer(k);
    trainer.start(message.method, message.data);
    run = message.run;
    watched = computed = 0;
  } else if (message.type === 'pause') {
    watched += (performance.now() - resumedAt) / 1000;
    return;
  }
  resumedAt = performance.now();
  if (trainer && trainer.steps < TOTAL_STEPS) slice();
};
