import type { Sampler } from './math/schedule';
import { SHAPES, type Drawing } from './shapes';
import { Target } from './scoring';

export const STEP_CHOICES = [4, 6, 10, 20, 50];

/** Everything the user can change, shared by both model views. */
export const state = {
  drawing: SHAPES[0].make() as Drawing,
  /** Goes up whenever the drawing changes, to notice that training is out of date. */
  version: 0,
  phase: 'idle' as 'idle' | 'running' | 'paused' | 'done',
  run: 0,
  trained: null as { version: number; drawing: Drawing } | null,

  guidance: 1,
  mix: 0,
  steps: 50,
  diffusionSampler: 'ddpm' as Exclude<Sampler, 'euler'>,

  /** Share of the sampling run on show, 0 at noise and 1 at the result. */
  progress: 1,
  playing: false,
  paths: true,
  field: false,
  /** Position under the pointer, shown in both model views. */
  probe: null as { x: number; y: number } | null,
};

export const hasDrawing = () => state.drawing.some(points => points.length > 0);
/** What the models on screen learned from; before training, the current drawing. */
export const shownDrawing = (): Drawing => state.trained?.drawing ?? state.drawing;

let target: Target | undefined;
export const forgetTarget = () => { target = undefined; };
export const currentTarget = () => target ??= new Target(shownDrawing());
