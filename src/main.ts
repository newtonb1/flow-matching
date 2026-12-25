import './style.css';
import { Kernel } from './math/kernel';
import kernelUrl from './math/kernel.wasm?url';
import { PARTICLES } from './math/sampler';
import type { Sampler } from './math/schedule';
import { TOTAL_STEPS } from './math/trainer';
import { WorkerPool } from './pool';
import { SHAPES } from './shapes';
import { beat, beforeTraining, currentTarget, forgetTarget, GUIDED, hasDrawing, isStale, shownDrawing, state, STEP_CHOICES, twoClasses, type Chapter } from './state';
import { caption, CHAPTERS, next as nextLabel, story, takeaway } from './tour';
import { blendRGB, clamp, LIT } from './ui/canvas';
import { Easel, type Tool } from './ui/easel';
import { Pane, startingNoise, type PaneEvents } from './ui/pane';
import { SPEED_STEPS, SpeedChart, stepsToReach, type Sweep } from './ui/speed';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const press = (el: Element, on: boolean) => el.setAttribute('aria-pressed', String(on));
const setText = (id: string, text: string) => { if ($(id).textContent !== text) $(id).textContent = text; };
const htmlShown = new Map<string, string>();        // reading innerHTML back would not do: the browser rewrites it
const setHtml = (id: string, html: string) => { if (htmlShown.get(id) !== html) { htmlShown.set(id, html); $(id).innerHTML = html; } };
const calmMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const REPLAY_SECONDS = 3.6;

const kernel = await Kernel.load(await (await fetch(kernelUrl)).arrayBuffer());
const pool = new WorkerPool();
const events: PaneEvents = { progress: trainingProgressed, scored: refresh, chooseGuidance: setGuidance, redraw };
const flow = new Pane('flow', 'Flow matching', kernel, pool, events);
const diffusion = new Pane('diffusion', 'Diffusion', kernel, pool, events);
const panes = [flow, diffusion];
const easel = new Easel($<HTMLCanvasElement>('draw'), $('brushRing'), drawingChanged);
const speedChart = new SpeedChart($<HTMLCanvasElement>('speedChart'), $('speedTip'));

function redraw(): void { for (const pane of panes) pane.dirty = true; }
function sample(): void { for (const pane of panes) pane.sample(); }
function refreshThumbnails(): void { if (state.chapter === 'explore') for (const pane of panes) pane.refreshThumbnails(); }

/* ---------------------------------------------------------------- chapters */
for (const [i, { id, name }] of CHAPTERS.entries()) {
  const b = document.createElement('button');
  b.innerHTML = `<i>${i + 1}</i><span>${name}</span>`;
  b.title = name;
  b.onclick = () => enter(id);
  $('chapters').append(b);
}

const place = () => CHAPTERS.findIndex(c => c.id === state.chapter);
/** The later chapters need something trained to show. */
const isOpen = (id: Chapter) => id === 'draw' || (id === 'teach' || id === 'train' ? hasDrawing() : !!state.trained);

/** The class sampled outside the Conditioning chapter, which starts with class B. */
let usualMix = 0;

/** Goes to a chapter and sets the stage for it. */
function enter(chapter: Chapter): void {
  if (!isOpen(chapter)) return;
  if (state.chapter === 'guide') { state.mix = usualMix; state.guidance = 1; state.paths = true; }
  usualMix = Math.round(state.mix);
  state.chapter = chapter;
  document.querySelector('main')!.dataset.chapter = chapter;
  for (const el of document.querySelectorAll<HTMLElement>('[data-in]'))
    el.classList.toggle('away', !el.dataset.in!.split(' ').includes(chapter) || chapter === 'guide' && !twoClasses() && !!el.closest('.rows'));
  $('timeName').textContent = chapter === 'teach' ? 'Noise' : 'Progress';
  easel.enabled = chapter === 'draw' || chapter === 'explore';
  state.probe = null;

  // outside Conditioning and Explore, the tour always shows plain sampling of one class
  if (chapter !== 'explore') { state.guidance = 1; state.mix = Math.round(state.mix); state.field = false; state.paths = true; }
  if (chapter === 'guide') {
    // in each example, guidance changes the samples of class B at least as much as those of class A
    if (twoClasses()) { state.guidance = 0; state.mix = 1; }
    state.paths = false;
    for (const pane of panes) pane.example = null;
  }
  // with one class drawn, ask for that one
  const [a, b] = shownDrawing();
  if (!a.length !== !b.length) state.mix = a.length ? 0 : 1;
  state.steps = chapter === 'speed' ? 6 : 50;
  showSettings();

  if (beforeTraining()) for (const pane of panes) pane.showLesson();
  else sample();
  for (const pane of panes) pane.drawStill();
  setProgress(chapter === 'draw' || beforeTraining() && chapter === 'train' ? 0 : 1);
  if (chapter === 'teach') { if (calmMotion) setProgress(ANSWER_AT); else play(0, ANSWER_AT); }
  if (!calmMotion && (chapter === 'generate' || chapter === 'speed')) play(1);
  if (chapter === 'speed') void measureSpeed();
  refreshThumbnails();
  refresh();
}

function goOn(): void {
  const { chapter, phase } = state;
  if (chapter === 'train' && (phase !== 'done' || isStale())) train();
  else if (chapter === 'explore') { if (phase === 'running' || phase === 'paused') togglePause(); else train(); }
  else if (chapter === 'guide' && twoClasses() && beat() !== 'guided') setGuidance(beat() === 'unconditional' ? 1 : GUIDED);
  else enter(CHAPTERS[place() + 1].id);
}
function goBack(): void {
  if (state.chapter === 'guide' && twoClasses() && beat() !== 'unconditional') setGuidance(beat() === 'guided' ? 1 : 0);
  else if (place() > 0) enter(CHAPTERS[place() - 1].id);
}
$('nextBtn').onclick = goOn;
$('backBtn').onclick = goBack;

/** Brings every word and button in line with the state. */
function refresh(): void {
  const { chapter, phase } = state, drawn = hasDrawing(), busy = phase === 'running' || phase === 'paused';
  const step = Math.min(...panes.map(p => p.step)), left = Math.ceil(Math.max(...panes.map(p => p.secondsLeft)));
  const { headline, lead } = story();
  setText('headline', headline);
  setHtml('lead', lead);
  for (const pane of panes) pane.setCaption(caption(pane));
  setHtml('takeaway', takeaway(flow, diffusion, speedChart.sweep ? verdict(speedChart.sweep) : ''));
  [...$('chapters').children].forEach((b, i) => {
    if (i === place()) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current');
    (b as HTMLButtonElement).disabled = !isOpen(CHAPTERS[i].id);
  });

  const next = $<HTMLButtonElement>('nextBtn');
  next.disabled = !drawn || chapter === 'train' && busy;
  setText('nextBtn', !flow.supported ? 'WebGL 2 is not available'
    : chapter === 'explore' ? { idle: 'Start training', running: 'Pause', paused: 'Resume', done: 'Train again' }[phase]
    : chapter === 'train' && phase === 'running' ? `Training, ${left} s left`
    : chapter === 'train' && phase === 'paused' ? 'Paused'
    : chapter === 'train' && (phase !== 'done' || isStale()) ? 'Start training'
    : nextLabel());
  $('backBtn').style.visibility = place() ? 'visible' : 'hidden';

  setText('status', phase === 'idle' ? 'not started' : `step ${step.toLocaleString()}`);
  $('pauseBtn').hidden = !busy;
  setText('pauseBtn', phase === 'paused' ? 'Resume' : 'Pause');
  $('restartBtn').hidden = phase === 'idle';
  $<HTMLButtonElement>('undoBtn').disabled = !easel.canUndo;
  $('drawEmpty').hidden = drawn;
  $('stale').hidden = beforeTraining() || chapter === 'train' || !drawn || !isStale();
}

/* ---------------------------------------------------------------- drawing */
function drawingChanged(): void {
  state.version++;
  easel.redraw();
  for (const b of $('presets').children) press(b, false);
  if (beforeTraining() && !easel.busy) for (const pane of panes) { pane.showLesson(); pane.drawStill(); }
  refresh();
}

function setTool(tool: Tool): void {
  easel.tool = tool;
  for (const b of $('tools').querySelectorAll('button')) press(b, b.dataset.tool === tool);
}
for (const b of $('tools').querySelectorAll('button')) b.onclick = () => setTool(b.dataset.tool as Tool);

for (const { name, hint, make } of SHAPES) {
  const b = document.createElement('button');
  b.textContent = name;
  b.title = hint;
  b.onclick = () => { easel.replace(make()); press(b, true); };
  $('presets').append(b);
}
const brush = $<HTMLInputElement>('brush');
brush.oninput = () => { easel.brush = +brush.value; };
$('undoBtn').onclick = () => easel.undo();
$('clearA').onclick = () => easel.wipe(0);
$('clearB').onclick = () => easel.wipe(1);
$('clearBtn').onclick = () => easel.wipe(0, 1);

/* ---------------------------------------------------------------- training */
let thumbnailsAt = 0;
const THUMBNAILS_EVERY_MS = 2500;

function train(): void {
  if (!hasDrawing()) return;
  const [a, b] = state.drawing;
  if (!a.length || !b.length) state.mix = usualMix = a.length ? 0 : 1;      // with one class drawn, ask for that one
  state.phase = 'running';
  state.run++;
  state.trained = { version: state.version, drawing: [a.slice(), b.slice()] };
  forgetTarget();
  speedChart.sweep = null;
  thumbnailsAt = performance.now();
  for (const pane of panes) { pane.setMix(state.mix); pane.train([Float32Array.from(a), Float32Array.from(b)]); }
  if (state.chapter === 'explore') { showSettings(); setProgress(1); refresh(); } else enter('train');
}

function togglePause(): void {
  const pausing = state.phase === 'running';
  state.phase = pausing ? 'paused' : 'running';
  for (const pane of panes) if (pausing) pane.pause(); else pane.resume();
  if (pausing) { sample(); refreshThumbnails(); }
  refresh();
}

function trainingProgressed(): void {
  if (state.phase === 'running') {
    if (panes.every(pane => pane.step >= TOTAL_STEPS)) {
      state.phase = 'done';
      sample();
      refreshThumbnails();
      void measureSpeed();
    } else if (performance.now() - thumbnailsAt > THUMBNAILS_EVERY_MS) {
      thumbnailsAt = performance.now();
      refreshThumbnails();
    }
  }
  refresh();
}
$('pauseBtn').onclick = togglePause;
$('restartBtn').onclick = $('staleBtn').onclick = train;

/* ---------------------------------------------------------------- quality at each number of steps */
let measured = '';

async function measureSpeed(): Promise<void> {
  const mix = Math.round(state.mix), key = `${state.run}, ${mix}`;
  if (state.phase !== 'done' || measured === key && speedChart.sweep) { showSpeed(); return; }
  measured = key;
  const score = async (pane: Pane, sampler: Sampler) => Promise.all(SPEED_STEPS.map(async steps => {
    const path = await pool.sample({ weights: pane.weights!, noise: startingNoise, offset: 0, sampler, steps, guidance: 1, mix });
    return currentTarget().score(path.subarray(path.length - PARTICLES * 2)).match[mix] ?? 0;
  }));
  const [euler, ddpm, ddim] = await Promise.all([score(flow, 'euler'), score(diffusion, 'ddpm'), score(diffusion, 'ddim')]);
  if (measured !== key || `${state.run}, ${mix}` !== key) return;
  speedChart.sweep = { euler, ddpm, ddim };
  showSpeed();
}

function verdict(sweep: Sweep): string {
  const sampler = state.diffusionSampler, name = sampler.toUpperCase();
  const bar = Math.floor(Math.min(sweep.euler[0], sweep[sampler][0]) * 100 - 8) / 100;
  const ours = stepsToReach(bar, sweep.euler), theirs = stepsToReach(bar, sweep[sampler]);
  if (!ours || !theirs) return '';
  const ratio = theirs / ours, times = ratio >= 1.95 ? Math.round(ratio) : ratio.toFixed(1);
  const compare = ratio > 1.05 ? `flow matching inference is about ${times}× faster` : ratio < 0.95 ? `diffusion inference is about ${(1 / ratio).toFixed(1)}× faster` : 'the inference cost of the two methods is equal';
  return `An overlap of at least ${Math.round(bar * 100)}% requires ${ours} sampling steps with flow matching and ${theirs} with diffusion (${name}). At equal overlap, ${compare}.`;
}

function showSpeed(): void {
  speedChart.current = state.steps;
  speedChart.draw();
  refresh();
}

/* ---------------------------------------------------------------- sampling controls */
for (const steps of STEP_CHOICES) {
  const b = document.createElement('button');
  b.textContent = String(steps);
  b.onclick = () => { state.steps = steps; settingChanged(); refreshThumbnails(); };
  $('steps').append(b);
}
const guidance = $<HTMLInputElement>('w'), mix = $<HTMLInputElement>('mix');
function setGuidance(w: number): void { state.guidance = w; settingChanged(); }
guidance.oninput = () => setGuidance(+guidance.value);
mix.oninput = () => { state.mix = +mix.value; settingChanged(); };
mix.onchange = refreshThumbnails;
for (const b of $('ask').children as HTMLCollectionOf<HTMLButtonElement>) b.onclick = () => {
  if (b.dataset.label === 'none') state.guidance = 0;
  else {
    state.mix = b.dataset.label === 'A' ? 0 : 1;
    if (state.guidance === 0) state.guidance = 1;
  }
  settingChanged();
};

for (const [sampler, title] of [['ddpm', 'Sampler that adds new Gaussian noise at every step'], ['ddim', 'Sampler that adds no noise; same trained network as DDPM']] as const) {
  const b = document.createElement('button');
  b.textContent = sampler.toUpperCase();
  b.title = title;
  b.dataset.sampler = sampler;
  b.onclick = () => { state.diffusionSampler = sampler; settingChanged(); refreshThumbnails(); };
  diffusion.tools.append(b);
}
diffusion.tools.dataset.in = 'generate speed explore';

/** Shows the settings on every control that has one. */
function showSettings(): void {
  const { guidance: w, mix: m, steps } = state;
  guidance.value = String(w);
  mix.value = String(m);
  $('wVal').textContent = `w = ${w.toFixed(1)}`;
  $('wHint').textContent = w === 0 ? 'unconditional' : w < 1 ? 'interpolated' : w === 1 ? 'conditional' : 'guided';
  $('mixVal').textContent = m === 0 ? 'A' : m === 1 ? 'B' : m.toFixed(2);
  $('mixVal').style.color = `rgb(${blendRGB(LIT, m)})`;
  for (const b of $('steps').children) press(b, b.textContent === String(steps));
  for (const b of diffusion.tools.querySelectorAll('button')) press(b, b.dataset.sampler === state.diffusionSampler);
  for (const b of $('ask').children as HTMLCollectionOf<HTMLElement>) press(b, b.dataset.label === (w === 0 ? 'none' : m === 0 ? 'A' : m === 1 ? 'B' : ''));
  press($('tPaths'), state.paths);
  press($('tField'), state.field);
  for (const pane of panes) pane.markGuidance();
  if (state.chapter === 'speed') { speedChart.current = steps; speedChart.draw(); }
}

function settingChanged(): void {
  showSettings();
  if (state.chapter === 'explore' || state.chapter === 'guide') setProgress(1);
  else { showProgress(state.progress); if (!state.playing && !calmMotion) play(1); }
  sample();
  refresh();
}

/* ---------------------------------------------------------------- playback */
const time = $<HTMLInputElement>('time');
/** Where the lesson comes to rest: far enough from the drawing to need an answer, near enough to read it. */
const ANSWER_AT = 0.68;
let stops: number[] = [];                // where playback is heading, and where it goes after that

function setPlaying(on: boolean): void {
  state.playing = on;
  $('playIcon').setAttribute('d', on ? 'M8 5v14M16 5v14' : 'M7 5v14l11-7z');
}
function showProgress(progress: number): void {
  state.progress = progress;
  time.value = String(progress);
  setText('stepLabel', `step ${Math.round(progress * state.steps)}/${state.steps}`);
  for (const pane of panes) pane.drawSchedule();
  redraw();
}
function setProgress(progress: number): void { setPlaying(false); showProgress(progress); }
function play(...to: number[]): void {
  stops = to;
  if (to[0] === 1 && state.progress >= 1) showProgress(0);
  setPlaying(true);
}
function togglePlay(): void {
  if (state.chapter === 'draw' || state.chapter === 'train' || state.chapter === 'guide') return;
  if (state.playing) setPlaying(false);
  else if (state.chapter === 'teach') { showProgress(1); play(0, ANSWER_AT); }
  else play(1);
}
$('playBtn').onclick = togglePlay;
time.oninput = () => setProgress(+time.value);

for (const [id, key] of [['tPaths', 'paths'], ['tField', 'field']] as const)
  $(id).onclick = () => { state[key] = !state[key]; press($(id), state[key]); redraw(); };

/* ---------------------------------------------------------------- help, keys, frames */
const help = $<HTMLDialogElement>('help');
$('helpBtn').onclick = () => help.showModal();
$('helpClose').onclick = () => help.close();
help.onclick = e => { if (e.target === help) help.close(); };

addEventListener('keydown', e => {
  if (help.open) return;
  const key = e.key.toLowerCase(), on = e.target as Element;
  if ((e.ctrlKey || e.metaKey) && key === 'z') { if (easel.enabled) { e.preventDefault(); easel.undo(); } return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (key === 'arrowright' && !on.closest('input')) { if (state.chapter !== 'train' && state.chapter !== 'explore' || state.chapter === 'train' && state.phase === 'done') goOn(); }
  else if (key === 'arrowleft' && !on.closest('input')) goBack();
  else if (key === ' ' && !on.closest('button, input')) { e.preventDefault(); togglePlay(); }
  else if (key === 'f' && state.chapter === 'explore') $('tField').click();
  else if (!easel.enabled) return;
  else if (key === '1') setTool('A');
  else if (key === '2') setTool('B');
  else if (key === 'e') easel.wipe(0, 1);
  else if (key === '[' || key === ']') brush.value = String(easel.brush = clamp(easel.brush + (key === ']' ? 0.01 : -0.01), 0.01, 0.12));
});
document.addEventListener('visibilitychange', sample);

let last = performance.now();
function frame(now: number): void {
  const seconds = clamp((now - last) / 1000, 0, 0.1);
  last = now;
  if (state.playing) {
    const by = seconds / REPLAY_SECONDS, away = stops[0] - state.progress;
    const next = Math.abs(away) <= by ? stops.shift()! : state.progress + Math.sign(away) * by;
    if (!stops.length) setPlaying(false);
    showProgress(next);
  }
  for (const pane of panes) pane.frame(now, seconds);
  requestAnimationFrame(frame);
}

let resizing = 0;
new ResizeObserver(() => {
  clearTimeout(resizing);
  resizing = window.setTimeout(() => { easel.redraw(); speedChart.draw(); for (const pane of panes) pane.drawStill(); }, 30);
}).observe(document.querySelector('main')!);

easel.redraw();
press($('presets').firstElementChild!, true);
enter('draw');
requestAnimationFrame(frame);
