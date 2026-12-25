import type { Sampler } from './math/schedule';
import { SHAPES, type Drawing } from './shapes';
import { Target } from './scoring';

export const STEP_CHOICES = [50, 20, 10, 6, 4];

/** The tour, in order. */
export type Chapter = 'draw' | 'teach' | 'train' | 'generate' | 'speed' | 'explore';

/** Everything the user can change, shared by both model views. */
export const state = {
  chapter: 'draw' as Chapter,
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
/** The first two chapters are about the current drawing; after that, about what the models learned from. */
export const beforeTraining = () => state.chapter === 'draw' || state.chapter === 'teach' || !state.trained;
export const shownDrawing = (): Drawing => beforeTraining() ? state.drawing : state.trained!.drawing;
export const isStale = () => !!state.trained && state.trained.version !== state.version;

let target: Target | undefined;
export const forgetTarget = () => { target = undefined; };
export const currentTarget = () => target ??= new Target(state.trained?.drawing ?? state.drawing);
