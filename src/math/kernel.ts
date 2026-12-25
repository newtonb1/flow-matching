/** The functions exported by assembly/index.ts, plus a simple allocator over their memory. */
interface Exports {
  memory: WebAssembly.Memory;
  heapBase: WebAssembly.Global;
  matmul(a: number, aRow: number, aCol: number, b: number, bias: number, out: number, rows: number, inner: number, cols: number): void;
  transpose(a: number, out: number, rows: number, cols: number): void;
  columnSums(a: number, out: number, rows: number, cols: number): void;
  multiply(a: number, b: number, length: number): void;
  silu(h: number, slope: number, length: number): void;
  adam(p: number, g: number, m: number, v: number, average: number, length: number, rate: number, fix2: number, keep: number): void;
}

/** A Float32Array that lives in WebAssembly memory, so its byteOffset doubles as its pointer. */
export type Shared = Float32Array<ArrayBuffer>;

export class Kernel {
  private next: number;

  private constructor(readonly fn: Exports) {
    this.next = fn.heapBase.value as number;
  }

  static async load(bytes: BufferSource): Promise<Kernel> {
    const { instance } = await WebAssembly.instantiate(bytes, { env: { abort: () => { throw new Error('kernel aborted'); } } });
    return new Kernel(instance.exports as unknown as Exports);
  }

  /** Never freed: each thread allocates its few networks once and reuses them. */
  allocate(length: number): Shared {
    const start = (this.next + 15) & ~15;
    this.next = start + length * 4;
    if (this.next > this.fn.memory.buffer.byteLength) throw new Error('kernel memory exhausted');
    return new Float32Array(this.fn.memory.buffer as ArrayBuffer, start, length);
  }
}
