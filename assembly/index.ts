// The arithmetic of the network, compiled to WebAssembly SIMD (four floats at a time).
// Everything about flow matching and diffusion lives in TypeScript under src/math;
// this file only knows about matrices. All pointers are byte offsets into memory.

/** First free byte. The TypeScript side lays out its own arrays from here. */
export const heapBase: usize = __heap_base;

/**
 * out[r][j] = bias[j] + sum over s of a(r, s) * b[s][j], for r < rows, s < inner, j < cols.
 * Row and column strides on `a` (in bytes) let the same code multiply by a or by its transpose.
 * Pass bias = 0 for none.
 */
export function matmul(
  a: usize, aRow: usize, aCol: usize, b: usize, bias: usize, out: usize,
  rows: i32, inner: i32, cols: i32,
): void {
  const width = <usize>cols << 2;
  for (let r = 0; r < rows; r++) {
    const row = a + <usize>r * aRow;
    const o = out + <usize>r * width;
    let j: i32 = 0;

    // 32 columns at a time: enough independent sums to keep the adders busy
    for (; j + 32 <= cols; j += 32) {
      const at = <usize>j << 2;
      let s0 = bias ? v128.load(bias + at, 0) : f32x4.splat(0);
      let s1 = bias ? v128.load(bias + at, 16) : f32x4.splat(0);
      let s2 = bias ? v128.load(bias + at, 32) : f32x4.splat(0);
      let s3 = bias ? v128.load(bias + at, 48) : f32x4.splat(0);
      let s4 = bias ? v128.load(bias + at, 64) : f32x4.splat(0);
      let s5 = bias ? v128.load(bias + at, 80) : f32x4.splat(0);
      let s6 = bias ? v128.load(bias + at, 96) : f32x4.splat(0);
      let s7 = bias ? v128.load(bias + at, 112) : f32x4.splat(0);
      let p = row, q = b + at;
      for (let s = 0; s < inner; s++) {
        const x = v128.load32_splat(p);
        s0 = f32x4.add(s0, f32x4.mul(x, v128.load(q, 0)));
        s1 = f32x4.add(s1, f32x4.mul(x, v128.load(q, 16)));
        s2 = f32x4.add(s2, f32x4.mul(x, v128.load(q, 32)));
        s3 = f32x4.add(s3, f32x4.mul(x, v128.load(q, 48)));
        s4 = f32x4.add(s4, f32x4.mul(x, v128.load(q, 64)));
        s5 = f32x4.add(s5, f32x4.mul(x, v128.load(q, 80)));
        s6 = f32x4.add(s6, f32x4.mul(x, v128.load(q, 96)));
        s7 = f32x4.add(s7, f32x4.mul(x, v128.load(q, 112)));
        p += aCol;
        q += width;
      }
      v128.store(o + at, s0, 0); v128.store(o + at, s1, 16);
      v128.store(o + at, s2, 32); v128.store(o + at, s3, 48);
      v128.store(o + at, s4, 64); v128.store(o + at, s5, 80);
      v128.store(o + at, s6, 96); v128.store(o + at, s7, 112);
    }

    for (; j < cols; j++) {
      const at = <usize>j << 2;
      let sum: f32 = bias ? load<f32>(bias + at) : 0;
      let p = row, q = b + at;
      for (let s = 0; s < inner; s++) {
        sum += load<f32>(p) * load<f32>(q);
        p += aCol;
        q += width;
      }
      store<f32>(o + at, sum);
    }
  }
}

/** out = transpose of a (rows x cols). */
export function transpose(a: usize, out: usize, rows: i32, cols: i32): void {
  for (let r = 0; r < rows; r++)
    for (let c = 0; c < cols; c++)
      store<f32>(out + (<usize>(c * rows + r) << 2), load<f32>(a + (<usize>(r * cols + c) << 2)));
}

/** out[j] = sum of column j of a (rows x cols). */
export function columnSums(a: usize, out: usize, rows: i32, cols: i32): void {
  for (let c = 0; c < cols; c++) {
    let sum: f32 = 0;
    for (let r = 0; r < rows; r++) sum += load<f32>(a + (<usize>(r * cols + c) << 2));
    store<f32>(out + (<usize>c << 2), sum);
  }
}

/** a *= b, elementwise. Length must be a multiple of 4. */
export function multiply(a: usize, b: usize, length: i32): void {
  const end = a + (<usize>length << 2);
  while (a < end) {
    v128.store(a, f32x4.mul(v128.load(a), v128.load(b)));
    a += 16;
    b += 16;
  }
}

/** e^x for four floats (Cephes expf: range reduction, then a degree-5 polynomial). */
// @ts-ignore: decorator
@inline
function exp4(x: v128): v128 {
  x = f32x4.min(f32x4.max(x, f32x4.splat(-87)), f32x4.splat(87));
  const n = f32x4.nearest(f32x4.mul(x, f32x4.splat(1.44269504088896341)));
  let r = f32x4.sub(x, f32x4.mul(n, f32x4.splat(0.693359375)));
  r = f32x4.add(r, f32x4.mul(n, f32x4.splat(2.12194440e-4)));
  let y = f32x4.splat(1.9875691500e-4);
  y = f32x4.add(f32x4.mul(y, r), f32x4.splat(1.3981999507e-3));
  y = f32x4.add(f32x4.mul(y, r), f32x4.splat(8.3334519073e-3));
  y = f32x4.add(f32x4.mul(y, r), f32x4.splat(4.1665795894e-2));
  y = f32x4.add(f32x4.mul(y, r), f32x4.splat(1.6666665459e-1));
  y = f32x4.add(f32x4.mul(y, r), f32x4.splat(5.0000001201e-1));
  y = f32x4.add(f32x4.mul(f32x4.mul(y, r), r), f32x4.add(r, f32x4.splat(1)));
  const scale = i32x4.shl(i32x4.add(i32x4.trunc_sat_f32x4_s(n), i32x4.splat(127)), 23);
  return f32x4.mul(y, scale);
}

/** SiLU, h = z * sigmoid(z), in place. If slope is not 0, also stores dh/dz there. Length: multiple of 4. */
export function silu(h: usize, slope: usize, length: i32): void {
  const one = f32x4.splat(1);
  const end = h + (<usize>length << 2);
  while (h < end) {
    const z = v128.load(h);
    const s = f32x4.div(one, f32x4.add(one, exp4(f32x4.neg(z))));
    v128.store(h, f32x4.mul(z, s));
    if (slope) {
      v128.store(slope, f32x4.mul(s, f32x4.add(one, f32x4.mul(z, f32x4.sub(one, s)))));
      slope += 16;
    }
    h += 16;
  }
}

/**
 * One Adam update, plus the running average of the weights that is used for sampling.
 * `rate` is the learning rate over the first-moment correction; `fix2` is 1 / second-moment correction.
 * Length must be a multiple of 4.
 */
export function adam(
  p: usize, g: usize, m: usize, v: usize, average: usize, length: i32, rate: f32, fix2: f32, keep: f32,
): void {
  const b1 = f32x4.splat(0.9), c1 = f32x4.splat(0.1);
  const b2 = f32x4.splat(0.999), c2 = f32x4.splat(0.001);
  const lr = f32x4.splat(rate), f2 = f32x4.splat(fix2), eps = f32x4.splat(1e-8);
  const old = f32x4.splat(keep), fresh = f32x4.splat(1 - keep);
  for (let i: usize = 0, n = <usize>length << 2; i < n; i += 16) {
    const gi = v128.load(g + i);
    const mi = f32x4.add(f32x4.mul(b1, v128.load(m + i)), f32x4.mul(c1, gi));
    const vi = f32x4.add(f32x4.mul(b2, v128.load(v + i)), f32x4.mul(c2, f32x4.mul(gi, gi)));
    const step = f32x4.div(f32x4.mul(lr, mi), f32x4.add(f32x4.sqrt(f32x4.mul(vi, f2)), eps));
    const pi = f32x4.sub(v128.load(p + i), step);
    v128.store(m + i, mi);
    v128.store(v + i, vi);
    v128.store(p + i, pi);
    v128.store(average + i, f32x4.add(f32x4.mul(old, v128.load(average + i)), f32x4.mul(fresh, pi)));
  }
}
