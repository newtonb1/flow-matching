import type { Kernel } from './kernel';
import { Network } from './network';
import { seededNormals } from './random';
import { alphaBar, flowTime, timestep, TIMESTEPS, type Sampler } from './schedule';

export const PARTICLES = 2000;
export const MAX_SAMPLING_STEPS = 50;
const BLOCK = 256;
/** Estimates of the clean point are clipped to just outside the drawing area, as DDPM clips to its data range. */
const CLIP = 1.5;

export interface SampleRequest {
  weights: Float32Array;
  /** Starting positions, x, y, x, y, … */
  noise: Float32Array;
  /** Index of the first of these particles within the full set. */
  offset: number;
  sampler: Sampler;
  steps: number;
  guidance: number;
  /** 0 asks for class A, 1 for class B, values between blend the two. */
  mix: number;
}

export class ParticleSampler {
  private readonly network: Network;
  private readonly classed = new Float32Array(BLOCK * 2);
  private readonly guided = new Float32Array(BLOCK * 2);
  /** The fresh noise DDPM adds, fixed per step and particle so that redrawing does not reshuffle the picture. */
  private freshNoise?: Float32Array;

  constructor(kernel: Kernel) {
    this.network = new Network(kernel, BLOCK);
  }

  /** Runs from noise to data. Returns the positions before the first step and after each one. */
  run(request: SampleRequest): Float32Array<ArrayBuffer> {
    const { noise, offset, sampler, steps } = request;
    this.network.weights.set(request.weights);
    if (sampler === 'ddpm') this.freshNoise ??= seededNormals(77, MAX_SAMPLING_STEPS * PARTICLES * 2);
    const n = noise.length / 2;
    const path = new Float32Array((steps + 1) * n * 2);
    path.set(noise);
    for (let s = 0; s < steps; s++) {
      for (let start = 0; start < n; start += BLOCK) {
        const size = Math.min(BLOCK, n - start);
        const from = (s * n + start) * 2;
        const now = path.subarray(from, from + size * 2);
        const next = path.subarray(from + n * 2, from + (n + size) * 2);
        if (sampler === 'euler') this.flowStep(now, next, s / steps, (s + 1) / steps, request);
        else this.diffusionStep(now, next, s / steps, (s + 1) / steps, request, (s * PARTICLES + offset + start) * 2);
      }
    }
    return path;
  }

  /** Follow the velocity for a moment. */
  private flowStep(x: Float32Array, next: Float32Array, p: number, q: number, request: SampleRequest): void {
    const velocity = this.predict(x, flowTime(p), request);
    const dt = flowTime(q) - flowTime(p);
    for (let i = 0; i < x.length; i++) next[i] = x[i] + velocity[i] * dt;
  }

  /** Remove some of the predicted noise. DDPM then adds a little fresh noise; DDIM does not. */
  private diffusionStep(x: Float32Array, next: Float32Array, p: number, q: number, request: SampleRequest, fresh: number): void {
    const k = timestep(p), a = alphaBar[k], aNext = alphaBar[timestep(q)];
    const predicted = this.predict(x, k / TIMESTEPS, request);
    const signal = Math.sqrt(a), noise = Math.sqrt(1 - a);
    const beta = 1 - a / aNext;                         // share of noise removed by this step
    const cleanWeight = Math.sqrt(aNext) * beta / (1 - a);
    const keepWeight = Math.sqrt(1 - beta) * (1 - aNext) / (1 - a);
    const spread = Math.sqrt(beta * (1 - aNext) / (1 - a));
    for (let i = 0; i < x.length; i++) {
      const clean = Math.max(-CLIP, Math.min(CLIP, (x[i] - noise * predicted[i]) / signal));
      next[i] = request.sampler === 'ddpm'
        ? cleanWeight * clean + keepWeight * x[i] + spread * this.freshNoise![fresh + i]
        : Math.sqrt(aNext) * clean + Math.sqrt(1 - aNext) * (x[i] - signal * clean) / noise;
    }
  }

  /** The network's output with classifier-free guidance: none + w · (class − none). */
  private predict(x: Float32Array, t: number, { guidance: w, mix }: SampleRequest): Float32Array {
    const { network, classed, guided } = this, n = x.length / 2;
    for (let i = 0; i < n; i++) {
      network.encode(i, x[i * 2], x[i * 2 + 1], t);
      network.setClass(i, 1 - mix, mix, 0);
    }
    // At w = 0 or 1 one of the two terms cancels, so it need not be computed.
    if (w !== 0) {
      network.forward(n);
      classed.set(network.output.subarray(0, n * 2));
      if (w === 1) return classed;
    }
    for (let i = 0; i < n; i++) network.setClass(i, 0, 0, 1);
    network.forward(n);
    for (let i = 0; i < n * 2; i++) guided[i] = network.output[i] + w * (classed[i] - network.output[i]);
    return guided;
  }
}
