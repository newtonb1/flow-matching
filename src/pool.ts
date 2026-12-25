import type { SampleRequest } from './math/sampler';
import type { FromWorker, ToWorker } from './messages';

export const newWorker = () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });

interface Task { request: SampleRequest; resolve: (path: Float32Array) => void }

/** A few workers shared by everything that needs samples drawn. */
export class SamplerPool {
  readonly size = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 3));
  private readonly idle = Array.from({ length: this.size }, newWorker);
  private readonly queue: Task[] = [];

  run(request: SampleRequest, urgent = false): Promise<Float32Array> {
    return new Promise(resolve => {
      if (urgent) this.queue.unshift({ request, resolve });
      else this.queue.push({ request, resolve });
      this.next();
    });
  }

  private next(): void {
    while (this.idle.length && this.queue.length) {
      const worker = this.idle.pop()!, { request, resolve } = this.queue.shift()!;
      worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
        if (data.type !== 'sampled') return;
        this.idle.push(worker);
        resolve(data.path);
        this.next();
      };
      worker.postMessage({ type: 'sample', request } satisfies ToWorker);
    }
  }
}
