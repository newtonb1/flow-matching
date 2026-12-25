// The lowest loss each method could reach on a drawing.
//
// Many drawn points and noise points lead to the same noisy position, so even a perfect model cannot
// know which pair it is looking at. The error it is left with follows from how spread out the possible
// drawn points are, given the position. That can be worked out exactly, without a network.
import { randn } from './random';
import { alphaBar, TIMESTEPS, type Method } from './schedule';
import { HIDE_CLASS, type Classes } from './trainer';

/** Detail finer than this is treated as blur. Otherwise a perfect model would memorise single points. */
const BLUR = 0.004;
const SAMPLES = 6000;
const MOST_POINTS = 1000;                // per class: plenty, and it keeps this quick

function thin(points: Float32Array): Float32Array {
  const n = points.length / 2, kept = Math.min(n, MOST_POINTS), out = new Float32Array(kept * 2);
  for (let i = 0; i < kept; i++) {
    const j = Math.floor(i * n / kept);
    out[i * 2] = points[j * 2]; out[i * 2 + 1] = points[j * 2 + 1];
  }
  return out;
}

export function lossFloor(method: Method, drawing: Classes): number {
  const classes = drawing.map(thin), present = [0, 1].filter(c => classes[c].length);
  let total = 0;
  for (let i = 0; i < SAMPLES; i++) {
    // times are spread evenly rather than drawn at random, which steadies the average
    const u = (i + Math.random()) / SAMPLES;
    const a2 = method === 'flow' ? u * u : alphaBar[1 + Math.floor(u * TIMESTEPS)];
    const signal = Math.sqrt(a2), noise = method === 'flow' ? 1 - u : Math.sqrt(1 - a2);
    const c = present[i % present.length], own = classes[c];
    const j = (Math.random() * own.length / 2 | 0) * 2;
    const x = signal * (own[j] + BLUR * randn()) + noise * randn();
    const y = signal * (own[j + 1] + BLUR * randn()) + noise * randn();

    // How likely is each drawn point to be the one behind this position?
    const considered = Math.random() < HIDE_CLASS ? present : [c];
    const v = a2 * BLUR * BLUR + noise * noise;
    let closest = Infinity;
    for (const k of considered) for (let p = 0, q = classes[k]; p < q.length; p += 2)
      closest = Math.min(closest, (x - signal * q[p]) ** 2 + (y - signal * q[p + 1]) ** 2);
    let sum = 0, mx = 0, my = 0, square = 0;
    for (const k of considered) {
      const q = classes[k], share = 2 / q.length;
      for (let p = 0; p < q.length; p += 2) {
        const d = (x - signal * q[p]) ** 2 + (y - signal * q[p + 1]) ** 2;
        const w = share * Math.exp((closest - d) / (2 * v));
        sum += w; mx += w * q[p]; my += w * q[p + 1]; square += w * (q[p] ** 2 + q[p + 1] ** 2);
      }
    }
    mx /= sum; my /= sum;
    // spread of the points themselves (pulled towards the position by the blur), plus the blur left over
    const between = Math.max(0, square / sum - mx * mx - my * my) * (noise * noise / v) ** 2;
    const within = 2 * BLUR * BLUR * noise * noise / v;
    const spread = (between + within) / 2;                 // per coordinate
    total += method === 'flow' ? spread / (noise * noise) : spread * a2 / (noise * noise);
  }
  return total / SAMPLES;
}
