import type { Kernel, Shared } from './kernel';
import { randn } from './random';

const POSITION_FREQS = 4;
const TIME_FREQS = 3;
/** x, y, t, sines and cosines of each, then the class as [A, B, none]. */
export const INPUTS = 3 + 4 * POSITION_FREQS + 2 * TIME_FREQS + 3;
export const OUTPUTS = 2;
const SIZES = [INPUTS, 64, 64, 64, OUTPUTS];

interface Layer { inputs: number; outputs: number; weights: number; biases: number }

const LAYERS: Layer[] = [];
let count = 0;
for (let l = 0; l < SIZES.length - 1; l++) {
  const inputs = SIZES[l], outputs = SIZES[l + 1];
  LAYERS.push({ inputs, outputs, weights: count, biases: count + inputs * outputs });
  count += inputs * outputs + outputs;
}
export const PARAMETERS = count;
const PADDED = (PARAMETERS + 3) & ~3;       // the kernel updates four weights at a time

/** Buffers only training needs. */
interface Training {
  gradient: Shared; m: Shared; v: Shared; average: Shared;
  slopes: Shared[];                          // derivative of each hidden activation
  deltas: Shared[];                          // gradient of the loss at each layer boundary
  transposed: Shared;
}

/**
 * A small fully connected network with SiLU activations. Both methods use exactly this one.
 * Weights are stored input-major: weight[i][o] connects input i to output o.
 */
export class Network {
  readonly weights: Shared;
  readonly input: Shared;
  readonly output: Shared;
  private readonly values: Shared[];
  private readonly training?: Training;

  constructor(private readonly kernel: Kernel, private readonly rows: number, trainable = false) {
    const array = (n: number) => kernel.allocate(n);
    this.weights = array(PADDED);
    this.values = SIZES.map(size => array(rows * size));
    this.input = this.values[0];
    this.output = this.values[SIZES.length - 1];
    if (trainable) this.training = {
      gradient: array(PADDED), m: array(PADDED), v: array(PADDED), average: array(PADDED),
      slopes: SIZES.slice(1, -1).map(size => array(rows * size)),
      deltas: SIZES.map(size => array(rows * size)),
      transposed: array(64 * 64),
    };
  }

  /** Random starting weights, N(0, 2 / inputs), with zero biases. */
  initialise(): void {
    this.weights.fill(0);
    for (const { inputs, outputs, weights } of LAYERS)
      for (let i = 0; i < inputs * outputs; i++) this.weights[weights + i] = randn() * Math.sqrt(2 / inputs);
    if (this.training) {
      this.training.m.fill(0);
      this.training.v.fill(0);
      this.training.average.set(this.weights);
    }
  }

  /** Writes one input row, except the class. Higher frequencies come from the double-angle identities. */
  encode(row: number, x: number, y: number, t: number): void {
    const X = this.input;
    let k = row * INPUTS;
    X[k++] = x; X[k++] = y; X[k++] = t;
    let sx = Math.sin(x * Math.PI / 2), cx = Math.cos(x * Math.PI / 2);
    let sy = Math.sin(y * Math.PI / 2), cy = Math.cos(y * Math.PI / 2);
    for (let f = 0; f < POSITION_FREQS; f++) {
      X[k++] = sx; X[k++] = sy; X[k++] = cx; X[k++] = cy;
      const nx = 2 * sx * cx, ny = 2 * sy * cy;
      cx = 1 - 2 * sx * sx; cy = 1 - 2 * sy * sy;
      sx = nx; sy = ny;
    }
    let st = Math.sin(t * Math.PI), ct = Math.cos(t * Math.PI);
    for (let f = 0; f < TIME_FREQS; f++) {
      X[k++] = st; X[k++] = ct;
      const n = 2 * st * ct;
      ct = 1 - 2 * st * st;
      st = n;
    }
  }

  setClass(row: number, a: number, b: number, none: number): void {
    const k = row * INPUTS + INPUTS - 3;
    this.input[k] = a; this.input[k + 1] = b; this.input[k + 2] = none;
  }

  /** Evaluates the first n input rows. The result is left in `output`. */
  forward(n: number, forTraining = false): void {
    const { fn } = this.kernel, base = this.weights.byteOffset;
    LAYERS.forEach((layer, l) => {
      const out = this.values[l + 1];
      fn.matmul(this.values[l].byteOffset, layer.inputs * 4, 4, base + layer.weights * 4, base + layer.biases * 4,
        out.byteOffset, n, layer.inputs, layer.outputs);
      if (l < LAYERS.length - 1)
        fn.silu(out.byteOffset, forTraining ? this.training!.slopes[l].byteOffset : 0, n * layer.outputs);
    });
  }

  /** Mean squared error of the full batch against `target`, with its gradient left in `gradient`. */
  backward(target: Float32Array): number {
    const { fn } = this.kernel, { gradient, slopes, deltas, transposed } = this.training!, n = this.rows;
    const last = deltas[LAYERS.length];
    let loss = 0;
    for (let i = 0; i < target.length; i++) {
      const error = this.output[i] - target[i];
      loss += error * error;
      last[i] = 2 * error / target.length;
    }
    for (let l = LAYERS.length - 1; l >= 0; l--) {
      const { inputs, outputs, weights, biases } = LAYERS[l];
      const delta = deltas[l + 1].byteOffset, base = gradient.byteOffset;
      // d loss / d weights = inputᵀ · delta
      fn.matmul(this.values[l].byteOffset, 4, inputs * 4, delta, 0, base + weights * 4, inputs, n, outputs);
      fn.columnSums(delta, base + biases * 4, n, outputs);
      if (l === 0) break;
      // d loss / d input = delta · weightsᵀ, then back through the activation
      fn.transpose(this.weights.byteOffset + weights * 4, transposed.byteOffset, inputs, outputs);
      fn.matmul(delta, outputs * 4, 4, transposed.byteOffset, 0, deltas[l].byteOffset, n, outputs, inputs);
      fn.multiply(deltas[l].byteOffset, slopes[l - 1].byteOffset, n * inputs);
    }
    return loss / target.length;
  }

  /** Adam (0.9, 0.999, 1e-8). `keep` is the decay of the averaged weights. */
  update(step: number, learningRate: number, keep: number): void {
    const { gradient, m, v, average } = this.training!;
    this.kernel.fn.adam(this.weights.byteOffset, gradient.byteOffset, m.byteOffset, v.byteOffset, average.byteOffset, PADDED,
      learningRate / (1 - 0.9 ** step), 1 / (1 - 0.999 ** step), keep);
  }

  get gradient(): Float32Array { return this.training!.gradient; }
  /** A copy of the averaged weights, which sample more cleanly than the latest ones. */
  averaged(): Float32Array<ArrayBuffer> { return this.training!.average.slice(); }
}
