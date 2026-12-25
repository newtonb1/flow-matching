// One model on screen: its particles, loss, schedule and guidance thumbnails.
import type { Kernel } from '../math/kernel';
import { Network } from '../math/network';
import { seededNormals } from '../math/random';
import { PARTICLES } from '../math/sampler';
import { alphaBar, blend, flowTime, timestep, TIMESTEPS, type Method, type Sampler } from '../math/schedule';
import { TOTAL_STEPS, type Classes } from '../math/trainer';
import type { FromWorker, Progress, ToWorker } from '../messages';
import { newWorker, type WorkerPool } from '../pool';
import { VIEW, type Score } from '../scoring';
import { beforeTraining, currentTarget, GUIDED, shownDrawing, state, twoClasses } from '../state';
import { arrow, bend, blendRGB, BONE, clamp, clear, LIT, locate, paintDrawing, paintFrame, toX, toY, WELL, type RGB, type Surface } from './canvas';
import { ParticleView } from './particles';

/** Paths are shown at this many moments, whatever the number of sampling steps. */
const FRAMES = 50;
const THUMBNAILS: [guidance: number, label: string][] =
  [[0, 'unconditional samples'], [1, 'conditional samples'], [2, 'guided samples'], [5, 'guided samples']];
const THUMBNAIL_PARTICLES = 700;
const GLIDE_MS = 800;
/** How good a match counts as having learned the drawing. */
export const PASS_MARK = 0.8;
/** The share of sampling steps completed at the point for which the Conditioning chapter shows predictions. */
const HALFWAY = 0.5;
const NO_LABEL: RGB = [227, 218, 201];
const PREVIEW_MS = 120;                  // shortest time between previews while training

/** Both models start from exactly the same noise. */
export const startingNoise = seededNormals(20240611, PARTICLES * 2);
const noise = startingNoise;

/** The Gaussian noise that diffusion adds in a lesson, frame by frame. */
let added: Float32Array | undefined;

/** A few particles whose whole paths are drawn boldly: those starting nearest to points on a circle. */
const TRACERS = Array.from({ length: 5 }, (_, k) => {
  const angle = (k + 0.3) / 5 * 2 * Math.PI;
  const away = (i: number) => Math.hypot(noise[i * 2] - 0.98 * Math.cos(angle), noise[i * 2 + 1] - 0.98 * Math.sin(angle));
  let best = 0;
  for (let i = 1; i < 700; i++) if (away(i) < away(best)) best = i;
  return best;
});

const GRID = 15;
const gridPoints = Float32Array.from({ length: GRID * GRID * 2 }, (_, k) => {
  const cell = k >> 1;
  return -1.1 + 2.2 * (k % 2 ? Math.floor(cell / GRID) : cell % GRID) / (GRID - 1);
});

export const percent = (v: number | null) => v === null ? '–' : `${Math.round(v * 100)}%`;
const length = (a: ArrayLike<number>) => Math.hypot(a[0], a[1]);
/** The angle between two directions, 0 to π. */
const angle = (ax: number, ay: number, bx: number, by: number) => Math.abs(Math.atan2(ax * by - ay * bx, ax * bx + ay * by));

interface Thumbnail { guidance: number; button: HTMLButtonElement; canvas: HTMLCanvasElement; caption: HTMLElement; ends: Float32Array | null; mix: number }

export interface PaneEvents {
  progress(): void;
  /** A new sample was scored. */
  scored(): void;
  chooseGuidance(guidance: number): void;
  /** Something shown in both views changed. */
  redraw(): void;
}

export class Pane {
  readonly tools: HTMLElement;
  readonly supported: boolean;
  /** How closely the latest sample matches the class asked for, 0 to 1. */
  match: number | null = null;
  /** The latest score, and what was asked for. */
  scored: { on: Score['on']; guidance: number; mix: number } | null = null;
  /** The match without guidance, for each class. */
  plainMatch: [number | null, number | null] = [null, null];
  /** The point for which the Conditioning chapter shows predictions. */
  example: { x: number; y: number; mix: number } | null = null;
  /** The training step at which the match first passed PASS_MARK. */
  passedAt: number | null = null;
  /** Distance a typical particle travels, as a multiple of going straight there. */
  travel: number | null = null;
  loss = 0;
  /** The lowest loss this method could reach on the drawing. */
  floor: number | null = null;
  step = 0;
  secondsLeft = 0;
  /** Why training stopped, if it broke. */
  private failure = '';
  /** Needs redrawing on the next frame. */
  dirty = true;

  private readonly find: <T extends HTMLElement>(selector: string) => T;
  private readonly worker = newWorker();
  private readonly network: Network;
  private readonly particles: ParticleView;
  private readonly thumbnails: Thumbnail[];
  weights: Float32Array | null = null;
  private curve: [number, number][] = [];
  private lossHover: number | null = null;

  // What is on screen glides towards the latest sample, so that updates look continuous.
  private readonly shown = new Float32Array((FRAMES + 1) * PARTICLES * 2);
  private readonly goal = new Float32Array((FRAMES + 1) * PARTICLES * 2);
  /** Counts changes of what `goal` is for, so that late samples can be told apart. */
  private epoch = 0;
  private shownMix = 0;
  private goalMix = 0;
  private shownGuidance = 1;
  private goalGuidance = 1;
  private glideUntil = 0;

  private wanted = false;
  private sampling = false;
  private sampledAt = 0;
  private thumbnailRound = 0;

  constructor(readonly method: Method, title: string, kernel: Kernel,
    private readonly pool: WorkerPool, private readonly events: PaneEvents) {
    const root = document.getElementById(method)!;
    root.append((document.getElementById('paneTemplate') as HTMLTemplateElement).content.cloneNode(true));
    this.find = selector => root.querySelector(selector)!;
    this.find('h2').textContent = title;
    this.tools = this.find('.tools');
    this.network = new Network(kernel, GRID * GRID);

    for (let f = 0; f <= FRAMES; f++) { this.shown.set(noise, f * PARTICLES * 2); this.goal.set(noise, f * PARTICLES * 2); }
    this.particles = new ParticleView(this.find('canvas.gl'), this.shown, PARTICLES, FRAMES, () => { this.dirty = true; });
    this.supported = this.particles.supported;

    this.worker.onmessage = ({ data }: MessageEvent<FromWorker>) => { if (data.type === 'progress') this.onProgress(data); };
    this.worker.onerror = e => { this.failure = e.message || 'the worker did not load'; this.drawLoss(); };

    this.thumbnails = THUMBNAILS.map(([guidance, label]) => {
      const button = document.createElement('button');
      button.className = 'tile';
      button.title = `Guidance weight w = ${guidance}: ${label}. The percentage is the overlap with the data. Click to select.`;
      button.innerHTML = `<canvas></canvas><span><b>w ${guidance}</b><i></i></span>`;
      button.onclick = () => events.chooseGuidance(guidance);
      this.find('.tiles').append(button);
      return { guidance, button, canvas: button.querySelector('canvas')!, caption: button.querySelector('i')!, ends: null, mix: 0 };
    });

    const over = this.find<HTMLCanvasElement>('canvas.over');
    const probe = (e: PointerEvent) => { const { x, y } = locate(e, over); state.probe = { x, y }; events.redraw(); };
    over.addEventListener('pointermove', probe);
    over.addEventListener('pointerdown', probe);
    over.addEventListener('pointerleave', () => { state.probe = null; events.redraw(); });

    const spark = this.find<HTMLCanvasElement>('canvas.spark');
    spark.addEventListener('pointermove', e => { this.lossHover = e.clientX - spark.getBoundingClientRect().left; this.drawLoss(); });
    spark.addEventListener('pointerleave', () => { this.lossHover = null; this.drawLoss(); });
  }

  private get sampler(): Sampler { return this.method === 'flow' ? 'euler' : state.diffusionSampler; }
  private send(message: ToWorker): void { this.worker.postMessage(message); }

  /* ------------------------------------------------------------ training */
  train(data: Classes): void {
    this.step = this.loss = this.secondsLeft = 0;
    this.floor = this.match = this.passedAt = this.travel = this.scored = this.example = null;
    this.plainMatch = [null, null];
    this.curve = [];
    this.failure = '';
    this.weights = null;
    this.epoch++;
    this.thumbnailRound++;
    for (const t of this.thumbnails) t.ends = null;
    this.find('.readout').hidden = true;
    this.send({ type: 'train', run: state.run, method: this.method, data });
    const { run } = state;
    void this.pool.lossFloor(this.method, data).then(loss => { if (run === state.run) { this.floor = loss; this.drawLoss(); } });
    this.drawStill();
  }

  pause(): void { this.send({ type: 'pause' }); }
  resume(): void { this.send({ type: 'resume' }); }

  private onProgress(message: Progress): void {
    if (message.run !== state.run) return;
    this.step = message.step;
    this.loss = message.loss;
    this.secondsLeft = message.secondsLeft;
    this.weights = message.weights;
    this.curve.push(...message.curve);
    this.network.weights.set(message.weights);
    this.drawLoss();
    this.sample();
    this.events.progress();
  }

  /* ------------------------------------------------------------ lesson */
  /**
   * Shows training examples instead of samples: particles that start on the drawing and leave it
   * the way this method makes them. For flow matching, each slides straight to its random spot.
   * For diffusion, each takes the random walk that defines the method: a little Gaussian noise per
   * timestep, with the timesteps between two frames added up.
   */
  showLesson(): void {
    this.epoch++;
    const [a, b] = state.drawing, ofA = this.lessonA();
    for (let f = FRAMES; f >= 0; f--) {
      const row = f * PARTICLES * 2, before = row + PARTICLES * 2, p = f / FRAMES;
      const keep = f === FRAMES ? 1 : alphaBar[timestep(p)] / alphaBar[timestep((f + 1) / FRAMES)];
      for (let i = 0; i < PARTICLES; i++) {
        const points = i < ofA ? a : b, j = (i * 7919) % (points.length / 2 || 1) * 2;
        for (let k = 0; k < 2; k++) {
          const start = points[j + k] ?? 0, at = i * 2 + k;
          this.goal[row + at] = f === FRAMES ? start
            : this.method === 'flow' ? flowTime(p) * start + (1 - flowTime(p)) * noise[at]
            : Math.sqrt(keep) * this.goal[before + at] + Math.sqrt(1 - keep) * (added ??= seededNormals(5, FRAMES * PARTICLES * 2))[row + at];
        }
      }
    }
    this.glideUntil = performance.now() + GLIDE_MS;
    this.find('.readout').hidden = true;
  }

  /** How many of the particles in a lesson belong to class A. */
  private lessonA(): number {
    const [a, b] = state.drawing;
    return !b.length ? PARTICLES : !a.length ? 0 : PARTICLES / 2;
  }

  setCaption(html: string): void {
    const caption = this.find('.caption');
    if (caption.innerHTML !== html) caption.innerHTML = html;
  }

  /* ------------------------------------------------------------ sampling */
  /** Asks for a fresh sample. Requests made while one is being drawn collapse into the latest. */
  sample(): void { this.wanted = true; void this.drawSample(); }

  private async drawSample(): Promise<void> {
    if (!this.wanted || this.sampling || document.hidden || !this.weights || beforeTraining()) return;
    const now = performance.now();
    if (state.phase === 'running' && now - this.sampledAt < PREVIEW_MS) return;   // the next progress message asks again
    this.wanted = false;
    this.sampling = true;
    this.sampledAt = now;
    const { guidance, mix, steps } = state, { weights, sampler, epoch, step } = this;
    const parts = Math.max(1, Math.floor(this.pool.size / 2)), share = Math.ceil(PARTICLES / parts);
    await Promise.all(Array.from({ length: parts }, async (_, part) => {
      const offset = part * share, some = noise.slice(offset * 2, (offset + share) * 2);
      const path = await this.pool.sample({ weights, noise: some, offset, sampler, steps, guidance, mix }, true);
      if (epoch === this.epoch) this.accept(path, offset, some.length / 2, steps);
    }));
    this.sampling = false;
    if (epoch === this.epoch) {
      this.goalMix = mix;
      this.goalGuidance = guidance;
      this.glideUntil = performance.now() + GLIDE_MS;
      this.showScore(mix, guidance);
      if (state.chapter === 'guide' && this.example?.mix !== mix) this.example = this.chooseExample(mix);
      this.travel = this.measureTravel();
      if (this.passedAt === null && this.match !== null && this.match >= PASS_MARK) this.passedAt = step;
      this.events.scored();
    }
    void this.drawSample();
  }

  /** Copies some particles' paths into the goal, stretched to the number of frames shown. */
  private accept(path: Float32Array, offset: number, count: number, steps: number): void {
    for (let f = 0; f <= FRAMES; f++) {
      const at = f / FRAMES * steps, low = Math.min(steps - 1, Math.floor(at)), along = at - low;
      const from = low * count * 2, to = from + count * 2, out = (f * PARTICLES + offset) * 2;
      for (let k = 0; k < count * 2; k++) this.goal[out + k] = path[from + k] + (path[to + k] - path[from + k]) * along;
    }
  }

  private measureTravel(): number {
    const { goal } = this, ratios: number[] = [];
    for (let i = 0; i < 500; i++) {
      const X = (f: number) => goal[(f * PARTICLES + i) * 2], Y = (f: number) => goal[(f * PARTICLES + i) * 2 + 1];
      let travelled = 0;
      for (let f = 0; f < FRAMES; f++) travelled += Math.hypot(X(f + 1) - X(f), Y(f + 1) - Y(f));
      ratios.push(travelled / Math.max(0.05, Math.hypot(X(FRAMES) - X(0), Y(FRAMES) - Y(0))));
    }
    return ratios.sort((a, b) => a - b)[250];
  }

  /** The loss to quote: once training is over, the average of its last stretch rather than its last wobble. */
  private get settledLoss(): number {
    if (this.step < TOTAL_STEPS) return this.loss;
    const end = this.curve.filter(([step]) => step > TOTAL_STEPS - 1200);
    return end.reduce((sum, [, loss]) => sum + loss, 0) / end.length;
  }

  private showScore(mix: number, guidance: number): void {
    const { on, match } = currentTarget().score(this.goal.subarray(FRAMES * PARTICLES * 2)), drawing = shownDrawing();
    this.find('.readout').hidden = false;
    this.find('.readA').hidden = !drawing[0].length;
    this.find('.readB').hidden = !drawing[1].length;
    this.find('.onA').textContent = percent(on[0]);
    this.find('.onB').textContent = percent(on[1]);
    // a match only means something against a single class that was asked for
    const wanted = guidance === 0 ? null : mix === 0 ? match[0] : mix === 1 ? match[1] : null;
    this.match = wanted;
    this.scored = { on, guidance, mix };
    if (guidance === 1 && (mix === 0 || mix === 1)) this.plainMatch[mix] = wanted;
    this.find('.match').textContent = wanted === null ? '' : `${percent(wanted)} overlap`;
  }

  refreshThumbnails(): void {
    if (!this.weights) return;
    const round = ++this.thumbnailRound, { weights, sampler } = this, { mix, steps } = state;
    for (const t of this.thumbnails) {
      void this.pool.sample({ weights, noise: noise.slice(0, THUMBNAIL_PARTICLES * 2), offset: 0, sampler, steps, guidance: t.guidance, mix }).then(path => {
        if (round !== this.thumbnailRound) return;
        t.ends = path.slice(path.length - THUMBNAIL_PARTICLES * 2);
        t.mix = mix;
        this.drawThumbnail(t);
      });
    }
  }

  markGuidance(): void {
    for (const t of this.thumbnails) t.button.setAttribute('aria-pressed', String(t.guidance === state.guidance));
  }

  setMix(mix: number): void { this.goalMix = mix; this.glideUntil = performance.now() + GLIDE_MS; }

  /* ------------------------------------------------------------ drawing */
  frame(now: number, seconds: number): void {
    if (this.glideUntil) {
      const { shown, goal } = this, arrived = now >= this.glideUntil;
      const a = arrived ? 1 : 1 - Math.exp(-seconds / 0.13);
      if (arrived) this.glideUntil = 0;
      for (let k = 0; k < shown.length; k++) shown[k] += (goal[k] - shown[k]) * a;
      this.shownMix += (this.goalMix - this.shownMix) * a;
      this.shownGuidance += (this.goalGuidance - this.shownGuidance) * a;
      this.particles.positionsChanged();
      this.dirty = true;
    }
    if (!this.dirty) return;
    this.dirty = false;
    const lesson = state.chapter === 'teach', idle = beforeTraining() && !lesson, ofA = this.lessonA();
    this.particles.draw({
      groups: lesson ? [{ color: LIT[0], count: ofA }, { color: LIT[1], count: PARTICLES - ofA }]
        : [{ color: idle ? [168, 161, 145] : blendRGB([NO_LABEL, blendRGB(LIT, this.shownMix)], Math.min(1, this.shownGuidance)), count: PARTICLES }],
      idle,
      // 2,000 random walks overlap into haze and say nothing that the bold paths do not
      paths: state.paths && this.sampler !== 'ddpm' && !lesson,
      progress: state.progress,
    });
    this.drawOver();
  }

  /** Everything that does not move: the drawing underneath, both charts and the thumbnails. */
  drawStill(): void {
    this.drawUnder();
    this.drawLoss();
    this.drawSchedule();
    for (const t of this.thumbnails) this.drawThumbnail(t);
    this.dirty = true;
  }

  drawUnder(): void {
    const surface = clear(this.find('canvas.under'));
    paintFrame(surface);
    paintDrawing(surface, shownDrawing(), 0.17, Math.max(1.4, surface.W / 270));
  }

  private drawThumbnail(t: Thumbnail): void {
    const surface = clear(t.canvas), { ctx, W } = surface, drawing = shownDrawing();
    let extent = 0;
    for (const points of drawing) for (const v of points) extent = Math.max(extent, Math.abs(v));
    const zoom = VIEW / clamp(extent * 1.18, 0.6, VIEW), radius = Math.max(1, W / 190);
    ctx.setTransform(zoom, 0, 0, zoom, W / 2 * (1 - zoom), W / 2 * (1 - zoom));
    paintDrawing(surface, drawing, 0.14, radius);
    t.caption.textContent = '';
    if (!t.ends) return;
    ctx.fillStyle = `rgba(${t.guidance ? blendRGB(LIT, t.mix) : NO_LABEL},0.75)`;
    for (let i = 0; i < t.ends.length; i += 2)
      ctx.fillRect(toX(t.ends[i], W) - radius * 0.55, toY(t.ends[i + 1], W) - radius * 0.55, radius * 1.1, radius * 1.1);
    if (t.guidance && (t.mix === 0 || t.mix === 1)) t.caption.textContent = percent(currentTarget().score(t.ends).match[t.mix]);
  }

  /** The baseline spans the whole of training, so the length of the line doubles as progress. */
  private drawLoss(): void {
    const { ctx, W, H, dpr } = clear(this.find('canvas.spark')), tip = this.find('.tip');
    this.find('.lossCap').textContent = this.failure ? `training failed, try reloading the page (${this.failure})`
      : this.step ? `loss ${this.settledLoss.toFixed(2)}${this.floor === null ? '' : ` ┄ irreducible ${this.floor.toFixed(2)}`}` : 'loss –';
    ctx.fillStyle = `rgba(${BONE},0.16)`;
    ctx.fillRect(0, H - dpr, W, dpr);
    tip.hidden = true;
    if (this.curve.length < 2) return;
    const most = Math.max(...this.curve.map(p => p[1]));
    const X = (step: number) => step / TOTAL_STEPS * W, Y = (loss: number) => H - 2 * dpr - loss / most * (H - 5 * dpr);
    ctx.fillStyle = `rgba(${BONE},0.6)`;
    ctx.fillRect(0, H - dpr, X(this.step), dpr);
    if (this.floor !== null) {
      ctx.setLineDash([4 * dpr, 3 * dpr]);
      ctx.strokeStyle = `rgba(${BONE},0.5)`;
      ctx.lineWidth = dpr;
      ctx.beginPath(); ctx.moveTo(0, Y(this.floor)); ctx.lineTo(W, Y(this.floor)); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = ctx.fillStyle = `rgb(${BONE})`;
    ctx.lineWidth = 1.4 * dpr;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    for (const [step, loss] of this.curve) ctx.lineTo(X(step), Y(loss));
    ctx.stroke();
    if (this.lossHover === null) return;
    const near = this.lossHover * dpr / W * TOTAL_STEPS;
    const [step, loss] = this.curve.reduce((a, b) => Math.abs(b[0] - near) < Math.abs(a[0] - near) ? b : a);
    ctx.beginPath(); ctx.arc(X(step), Y(loss), 3 * dpr, 0, 6.2832); ctx.fill();
    tip.hidden = false;
    tip.textContent = `step ${step.toLocaleString()} · loss ${loss.toFixed(3)}`;
    tip.style.left = `${clamp(X(step) / dpr - tip.offsetWidth / 2, 0, Math.max(0, W / dpr - tip.offsetWidth))}px`;
  }

  /** Signal and noise in each particle over the sampling run, with a marker at the moment shown. */
  drawSchedule(): void {
    const { ctx, W, H, dpr } = clear(this.find('canvas.sched'));
    ctx.fillStyle = `rgba(${BONE},0.16)`;
    ctx.fillRect(0, H - dpr, W, dpr);
    ctx.lineWidth = 1.4 * dpr;
    for (const [part, alpha, dash] of [[1, 0.45, [3 * dpr, 3 * dpr]], [0, 1, []]] as const) {
      ctx.setLineDash([...dash]);
      ctx.strokeStyle = `rgba(${BONE},${alpha})`;
      ctx.beginPath();
      for (let i = 0; i <= 60; i++) ctx.lineTo(i / 60 * W, H - 2 * dpr - blend(this.method, i / 60)[part] * (H - 4 * dpr));
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.fillStyle = `rgba(${BONE},0.7)`;
    ctx.fillRect(clamp(state.progress * W - dpr / 2, 0, W - dpr), 0, dpr, H);
  }

  private drawOver(): void {
    const surface = clear(this.find('canvas.over'));
    if (state.chapter === 'teach') { this.drawAnswers(surface); return; }
    if (!this.weights || beforeTraining()) return;
    if (state.chapter === 'guide') { if (twoClasses()) this.drawTwoAnswers(surface); return; }
    const p = Math.min(state.progress, 0.96);           // just before the end, where there is still something to predict
    if (state.field) this.drawField(surface, p);
    if (state.paths) this.drawTracers(surface);
    if (state.probe) this.drawProbe(surface, p, state.probe);
  }

  /**
   * What the network says at some positions, for no class, the requested class, and guided.
   * Arrows show which way particles are pushed: the velocity, or away from the predicted noise.
   */
  private ask(points: Float32Array, p: number, guidance = state.guidance, mix = state.mix) {
    const { network } = this, n = points.length / 2, flow = this.method === 'flow';
    const t = flow ? flowTime(p) : timestep(p) / TIMESTEPS;
    const read = (classed: boolean) => {
      for (let i = 0; i < n; i++) network.setClass(i, classed ? 1 - mix : 0, classed ? mix : 0, classed ? 0 : 1);
      network.forward(n);
      return network.output.slice(0, n * 2);
    };
    for (let i = 0; i < n; i++) network.encode(i, points[i * 2], points[i * 2 + 1], t);
    const classed = read(true), none = read(false);
    const guided = none.map((v, k) => v + guidance * (classed[k] - v));
    const [signal, spread] = blend(this.method, p);
    // where the model thinks each position will end up
    const land = (a: Float32Array) => a.map((v, k) => flow ? points[k] + (1 - t) * v : clamp((points[k] - spread * v) / signal, -1.5, 1.5));
    const push = (a: Float32Array) => flow ? a : a.map(v => -v);
    return { none: push(none), classed: push(classed), guided: push(guided), guess: land(guided), guessNone: land(none), guessClassed: land(classed) };
  }

  /** Finds a point whose predictions lie in clearly different directions, with room on screen for all three. */
  private chooseExample(mix: number): Pane['example'] {
    const from = Math.round(HALFWAY * FRAMES) * PARTICLES * 2, points = this.goal.slice(from, from + GRID * GRID * 2);
    const { guess, guessNone, guessClassed } = this.ask(points, HALFWAY, GUIDED, mix);
    let best = 0, most = -Infinity;
    for (let i = 0; i < GRID * GRID; i++) {
      const [x, y] = [i * 2, i * 2 + 1], far = (a: Float32Array) => Math.hypot(a[x] - points[x], a[y] - points[y]);
      const edge = Math.max(...[points, guess, guessNone, guessClassed].flatMap(a => [Math.abs(a[x]), Math.abs(a[y])]));
      const apart = Math.hypot(guessClassed[x] - guessNone[x], guessClassed[y] - guessNone[y]);
      const turn = angle(guessNone[x] - points[x], guessNone[y] - points[y], guessClassed[x] - points[x], guessClassed[y] - points[y]);
      const score = Math.min(turn, 0.9) + Math.min(apart, 0.5) / 2
        - 4 * Math.max(0, 0.45 - Math.min(far(guess), far(guessNone), far(guessClassed))) - 10 * Math.max(0, edge - 1);
      if (score > most) { most = score; best = i; }
    }
    return { x: points[best * 2], y: points[best * 2 + 1], mix };
  }

  /**
   * The predicted data point for one noisy point: unconditional, conditional and guided. The three lie on
   * one line, and w sets the position of the guided prediction on the line. The same holds for both methods.
   */
  private drawTwoAnswers({ ctx, W, dpr }: Surface): void {
    const at = state.probe ?? this.example, w = this.shownGuidance;
    if (!at) return;
    const { guess, guessNone, guessClassed } = this.ask(Float32Array.of(at.x, at.y), HALFWAY, w, this.goalMix);
    const point = (a: ArrayLike<number>): [number, number] => [toX(a[0], W), toY(a[1], W)];
    const start = point([at.x, at.y]), none = point(guessNone), classed = point(guessClassed), guided = point(guess);
    const ink = `rgb(${blendRGB(LIT, this.goalMix)})`, bone = `rgb(${BONE})`, grey = '#a8a294';
    // arrows that would lie on top of each other bow apart
    const turn = angle(none[0] - start[0], none[1] - start[1], classed[0] - start[0], classed[1] - start[1]), bow = 0.24 * Math.max(0, 1 - turn / 0.4);
    const lines: [number, number][] = [];                // points along everything drawn, for the names to avoid
    const trace = (from: [number, number], to: [number, number], bent: number) => {
      const by = bend(...from, ...to, bent);
      for (let s = 0; s <= 1; s += 0.04) lines.push([0, 1].map(k => (1 - s) ** 2 * from[k] + 2 * s * (1 - s) * by[k] + s * s * to[k]) as [number, number]);
    };
    const outlined = (to: [number, number], color: string, width: number, bent: number) => {
      arrow(ctx, ...start, ...to, WELL, (width + 3) * dpr, (width * 3 + 7) * dpr, bent);
      arrow(ctx, ...start, ...to, color, width * dpr, (width * 3 + 4) * dpr, bent);
      trace(start, to, bent);
    };
    const tags: [string, string, [number, number]][] = [];
    outlined(none, grey, 2, bow);
    tags.push(['unconditional', grey, none]);
    if (w > 0.05) { outlined(classed, ink, 2.4, 0); tags.push([`conditional (${'AB'[Math.round(this.goalMix)]})`, ink, classed]); }
    if (w > 1.05) {
      ctx.setLineDash([3 * dpr, 3 * dpr]);
      ctx.strokeStyle = `rgba(${BONE},0.8)`;
      ctx.lineWidth = 1.2 * dpr;
      ctx.beginPath(); ctx.moveTo(...none); ctx.lineTo(...guided); ctx.stroke();
      ctx.setLineDash([]);
      trace(none, guided, 0);
      outlined(guided, bone, 3, -bow);
      tags.push([`guided (w = ${w.toFixed(1).replace('.0', '')})`, bone, guided]);
    }
    ctx.fillStyle = bone;
    ctx.strokeStyle = WELL;
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath(); ctx.arc(...start, 5 * dpr, 0, 6.2832); ctx.fill(); ctx.stroke();

    // each name goes beyond its arrow or to one side of the tip, wherever it covers the least
    ctx.font = `600 ${12 * dpr}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    const placed: { x: number; y: number; half: number }[] = [];
    for (const [text, color, [tx, ty]] of tags.reverse()) {
      const reach = Math.hypot(tx - start[0], ty - start[1]) || 1, ux = (tx - start[0]) / reach, uy = (ty - start[1]) / reach;
      const half = ctx.measureText(text).width / 2 + 5 * dpr, high = 9 * dpr;
      let least = Infinity, x = 0, y = 0;
      for (const away of [1, 2, 3]) for (const turned of [0, 0.8, -0.8, 1.57, -1.57, 2.2, -2.2]) {
        const dx = ux * Math.cos(turned) - uy * Math.sin(turned), dy = ux * Math.sin(turned) + uy * Math.cos(turned);
        const X = clamp(tx + dx * (half + 6 * dpr * away), half + 2 * dpr, W - half - 2 * dpr), Y = clamp(ty + dy * (high + 9 * dpr * away), high + 2 * dpr, W - 32 * dpr);
        const covered = lines.filter(([px, py]) => Math.abs(px - X) < half + 2 * dpr && Math.abs(py - Y) < high + 2 * dpr).length
          + 1000 * placed.filter(o => Math.abs(o.x - X) < o.half + half && Math.abs(o.y - Y) < 2 * high + 2 * dpr).length;
        const cost = covered + Math.abs(turned) + 3 * (away - 1);
        if (cost < least) { least = cost; x = X; y = Y; }
      }
      placed.push({ x, y, half });
      ctx.fillStyle = `${WELL}d9`;
      ctx.beginPath(); ctx.roundRect(x - half, y - high, half * 2, high * 2, 4 * dpr); ctx.fill();
      ctx.fillStyle = color;
      ctx.fillText(text, x, y);
    }
  }

  private drawField({ ctx, W, dpr }: Surface, p: number): void {
    const { guided } = this.ask(gridPoints, p), cell = toX(2.2 / (GRID - 1), W) - toX(0, W);
    for (let i = 0; i < GRID * GRID; i++) {
      const vx = guided[i * 2], vy = guided[i * 2 + 1], size = Math.hypot(vx, vy) || 1e-6;
      const reach = cell * 0.8 * Math.tanh(size / 1.4) / 2, dx = vx / size * reach, dy = -vy / size * reach;
      const x = toX(gridPoints[i * 2], W), y = toY(gridPoints[i * 2 + 1], W);
      arrow(ctx, x - dx, y - dy, x + dx, y + dy, `rgba(${BONE},${0.1 + 0.38 * Math.tanh(size / 1.6)})`, dpr, 4.5 * dpr);
    }
  }

  /** For a few training examples: how each dot left the drawing and, at rest, the answer that sends it back. */
  private drawAnswers({ ctx, W, dpr }: Surface): void {
    const head = state.progress * FRAMES, low = Math.min(FRAMES - 1, Math.floor(head)), along = head - low;
    const [signal] = blend(this.method, state.progress), bone = `rgb(${BONE})`;
    ctx.lineJoin = ctx.lineCap = 'round';
    for (const i of TRACERS) {
      const X = (f: number) => toX(this.shown[(f * PARTICLES + i) * 2], W), Y = (f: number) => toY(this.shown[(f * PARTICLES + i) * 2 + 1], W);
      const x = X(low) + (X(low + 1) - X(low)) * along, y = Y(low) + (Y(low + 1) - Y(low)) * along;
      ctx.strokeStyle = `rgba(${BONE},0.42)`;
      ctx.lineWidth = 1.3 * dpr;
      ctx.beginPath();
      for (let f = FRAMES; f > low; f--) ctx.lineTo(X(f), Y(f));
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.beginPath(); ctx.arc(X(FRAMES), Y(FRAMES), 3 * dpr, 0, 6.2832); ctx.stroke();     // open circle: where it began
      if (!state.playing && state.progress < 0.98) {
        // Flow matching points along the line to the drawing. Diffusion subtracts all the noise so far, which
        // lands on the drawn point, pulled slightly to the centre by the way diffusion scales its input.
        const last = (FRAMES * PARTICLES + i) * 2, scale = this.method === 'flow' ? 1 : signal;
        arrow(ctx, x, y, toX(scale * this.shown[last], W), toY(scale * this.shown[last + 1], W), bone, 2.4 * dpr, 10 * dpr);
      }
      ctx.fillStyle = bone;
      ctx.strokeStyle = WELL;
      ctx.beginPath(); ctx.arc(x, y, 4 * dpr, 0, 6.2832); ctx.fill(); ctx.stroke();
    }
  }

  /** Whole paths of a few particles. Older parts fade, so the recent motion reads first. */
  private drawTracers({ ctx, W, dpr }: Surface): void {
    const head = state.progress * FRAMES, low = Math.min(FRAMES - 1, Math.floor(head)), along = head - low;
    ctx.lineCap = 'round';
    for (const i of TRACERS) {
      const X = (f: number) => toX(this.shown[(f * PARTICLES + i) * 2], W), Y = (f: number) => toY(this.shown[(f * PARTICLES + i) * 2 + 1], W);
      const x = X(low) + (X(low + 1) - X(low)) * along, y = Y(low) + (Y(low + 1) - Y(low)) * along;
      ctx.lineWidth = 1.3 * dpr;
      for (let f = 0; f <= low; f++) {
        ctx.strokeStyle = `rgba(${BONE},${0.05 + 0.75 * ((f + 1) / (low + 1)) ** 3.5})`;
        ctx.beginPath();
        ctx.moveTo(X(f), Y(f));
        if (f === low) ctx.lineTo(x, y); else ctx.lineTo(X(f + 1), Y(f + 1));
        ctx.stroke();
      }
      ctx.strokeStyle = `rgba(${BONE},0.55)`;            // open circle: where it started
      ctx.beginPath(); ctx.arc(X(0), Y(0), 2.8 * dpr, 0, 6.2832); ctx.stroke();
      ctx.fillStyle = `rgb(${BONE})`;                    // filled circle: where it is now
      ctx.strokeStyle = WELL;
      ctx.beginPath(); ctx.arc(x, y, 3.4 * dpr, 0, 6.2832); ctx.fill(); ctx.stroke();
    }
  }

  private drawProbe({ ctx, W, dpr }: Surface, p: number, at: { x: number; y: number }): void {
    const { none, classed, guided, guess } = this.ask(Float32Array.of(at.x, at.y), p);
    const x = toX(at.x, W), y = toY(at.y, W);
    // one unit is drawn as 0.3 of the drawing's, shrunk if the longest arrow would get too big
    const unit = Math.min(0.3, 0.7 / Math.max(1e-6, length(none), length(classed), length(guided))) * (toX(1, W) - toX(0, W));
    const tip = (a: Float32Array): [number, number] => [x + a[0] * unit, y - a[1] * unit];
    const bone = `rgb(${BONE})`, grey = '#8d877b', color = `rgb(${blendRGB(LIT, state.mix) as RGB})`;
    ctx.setLineDash([3 * dpr, 3 * dpr]);
    ctx.strokeStyle = `rgba(${BONE},0.6)`;
    ctx.lineWidth = dpr;
    ctx.beginPath(); ctx.moveTo(...tip(none)); ctx.lineTo(...tip(guided)); ctx.stroke();
    ctx.setLineDash([]);
    arrow(ctx, x, y, ...tip(guided), bone, 3 * dpr, 11 * dpr);
    arrow(ctx, x, y, ...tip(none), grey, 2 * dpr, 9 * dpr);
    arrow(ctx, x, y, ...tip(classed), color, 2 * dpr, 9 * dpr);
    ctx.fillStyle = ctx.strokeStyle = bone;
    ctx.beginPath(); ctx.arc(x, y, 3 * dpr, 0, 6.2832); ctx.fill();
    ctx.lineWidth = 1.5 * dpr;                           // open ring: where the model thinks this ends up
    ctx.beginPath(); ctx.arc(toX(guess[0], W), toY(guess[1], W), 7 * dpr, 0, 6.2832); ctx.stroke();

    const symbol = this.method === 'flow' ? 'v' : '−ε';
    const width = 158 * dpr, left = x > W / 2 ? 8 * dpr : W - width - 8 * dpr, top = 8 * dpr;
    ctx.fillStyle = `${WELL}f2`;
    ctx.strokeStyle = `rgba(${BONE},0.2)`;
    ctx.lineWidth = dpr;
    ctx.beginPath(); ctx.roundRect(left, top, width, 62 * dpr, 6 * dpr); ctx.fill(); ctx.stroke();
    ctx.font = `${11 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.textBaseline = 'middle';
    ([[grey, 'no label', none], [color, 'label', classed], [bone, 'guided', guided]] as const).forEach(([ink, label, value], i) => {
      const row = top + (13 + 18 * i) * dpr;
      ctx.fillStyle = ink; ctx.fillRect(left + 9 * dpr, row - dpr, 10 * dpr, 2 * dpr);
      ctx.fillStyle = bone; ctx.textAlign = 'left'; ctx.fillText(`${symbol} ${label}`, left + 25 * dpr, row);
      ctx.fillStyle = '#a8a294'; ctx.textAlign = 'right'; ctx.fillText(length(value).toFixed(2), left + width - 9 * dpr, row);
    });
  }
}
