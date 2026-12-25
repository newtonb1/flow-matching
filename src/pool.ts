import type { SampleRequest } from './math/sampler';
import type { Method } from './math/schedule';
import type { Classes } from './math/trainer';
import type { FromWorker, ToWorker } from './messages';

export const newWorker = () => new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });

interface Task { message: ToWorker; done: (reply: FromWorker) => void }

/** A few workers shared by everything that needs samples drawn or numbers worked out. */
export class WorkerPool {
  readonly size = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 3));
  private readonly idle = Array.from({ length: this.size }, newWorker);
  private readonly queue: Task[] = [];

  async sample(request: SampleRequest, urgent = false): Promise<Float32Array> {
    const reply = await this.ask({ type: 'sample', request }, urgent);
    if (reply.type !== 'sampled') throw new Error('unexpected reply');
    return reply.path;
  }

  async lossFloor(method: Method, data: Classes): Promise<number> {
    const reply = await this.ask({ type: 'floor', method, data });
    if (reply.type !== 'floor') throw new Error('unexpected reply');
    return reply.loss;
  }

  private ask(message: ToWorker, urgent = false): Promise<FromWorker> {
    return new Promise(done => {
      if (urgent) this.queue.unshift({ message, done });
      else this.queue.push({ message, done });
      this.next();
    });
  }

  private next(): void {
    while (this.idle.length && this.queue.length) {
      const worker = this.idle.pop()!, { message, done } = this.queue.shift()!;
      worker.onmessage = ({ data }: MessageEvent<FromWorker>) => { this.idle.push(worker); done(data); this.next(); };
      worker.postMessage(message);
    }
  }
}
