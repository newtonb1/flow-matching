import './style.css';
import { Kernel } from './math/kernel';
import kernelUrl from './math/kernel.wasm?url';
import { TOTAL_STEPS } from './math/trainer';
import { SamplerPool } from './pool';
import { SHAPES } from './shapes';
import { forgetTarget, hasDrawing, shownDrawing, state, STEP_CHOICES } from './state';
import { blendRGB, clamp, LIT } from './ui/canvas';
import { Easel, type Tool } from './ui/easel';
import { Pane, type PaneEvents } from './ui/pane';

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const press = (el: Element, on: boolean) => el.setAttribute('aria-pressed', String(on));
const calmMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const REPLAY_SECONDS = 3.6;
const THUMBNAILS_EVERY_MS = 2500;

const kernel = await Kernel.load(await (await fetch(kernelUrl)).arrayBuffer());
const pool = new SamplerPool();
const events: PaneEvents = { progress: trainingProgressed, chooseGuidance: w => { $<HTMLInputElement>('w').value = String(w); setGuidance(w); }, redraw };
const panes = [
  new Pane('flow', 'Flow matching', 'predicts velocity', kernel, pool, events),
  new Pane('diffusion', 'Diffusion', 'predicts noise', kernel, pool, events),
];
const easel = new Easel($<HTMLCanvasElement>('draw'), $('brushRing'), drawingChanged);

function redraw(): void { for (const pane of panes) pane.dirty = true; }
function sample(): void { for (const pane of panes) pane.sample(); }
function refreshThumbnails(): void { for (const pane of panes) pane.refreshThumbnails(); }

/* ---------------------------------------------------------------- drawing */
function drawingChanged(): void {
  state.version++;
  easel.redraw();
  for (const b of $('presets').children) press(b, false);
  if (!state.trained && !easel.busy) {      // once trained, the model views keep showing what they learned from
    forgetTarget();
    for (const pane of panes) pane.drawStill();
  }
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

function train(): void {
  if (!hasDrawing()) return;
  const [a, b] = state.drawing;
  // with only one class drawn, ask for that one
  if (!a.length || !b.length) {
    const only = a.length ? 0 : 1;
    $<HTMLInputElement>('mix').value = String(only);
    setMix(only);
    for (const pane of panes) pane.setMix(only);
  }
  state.phase = 'running';
  state.run++;
  state.trained = { version: state.version, drawing: [a.slice(), b.slice()] };
  forgetTarget();
  setProgress(1);
  thumbnailsAt = performance.now();
  for (const pane of panes) pane.train([Float32Array.from(a), Float32Array.from(b)]);
  refresh();
}

function toggleTraining(): void {
  if (state.phase === 'running') {
    state.phase = 'paused';
    for (const pane of panes) pane.pause();
    sample();
    refreshThumbnails();
  } else if (state.phase === 'paused') {
    state.phase = 'running';
    for (const pane of panes) pane.resume();
  } else train();
  refresh();
}

function trainingProgressed(): void {
  if (state.phase === 'running') {
    if (panes.every(pane => pane.step >= TOTAL_STEPS)) {
      state.phase = 'done';
      sample();
      refreshThumbnails();
      if (!calmMotion) play();
    } else if (performance.now() - thumbnailsAt > THUMBNAILS_EVERY_MS) {
      thumbnailsAt = performance.now();
      refreshThumbnails();
    }
  }
  refresh();
}
$('trainBtn').onclick = $('ctaBtn').onclick = toggleTraining;
$('restartBtn').onclick = $('staleBtn').onclick = train;

/** Brings buttons and messages in line with the state. */
function refresh(): void {
  const { phase, trained, version } = state, drawn = hasDrawing(), active = phase === 'running' || phase === 'paused';
  $('trainBtn').textContent = { idle: 'Train both', running: 'Pause', paused: 'Resume', done: 'Train again' }[phase];
  $<HTMLButtonElement>('trainBtn').disabled = !drawn && !active;
  $('restartBtn').hidden = !active;
  $<HTMLButtonElement>('undoBtn').disabled = !easel.canUndo;
  const step = Math.min(...panes.map(p => p.step)), left = Math.max(...panes.map(p => p.secondsLeft));
  $('status').textContent = phase === 'running' && step ? `${Math.ceil(left)} s left`
    : phase === 'paused' ? `paused at step ${step.toLocaleString()}`
    : phase === 'done' ? `${TOTAL_STEPS.toLocaleString()} steps each` : '';
  $('drawEmpty').hidden = drawn;
  $('prompt').hidden = !!trained;
  $<HTMLButtonElement>('ctaBtn').disabled = !drawn;
  $('promptText').textContent = !panes[0].supported ? 'This browser does not support WebGL 2'
    : drawn ? 'Both models start as pure noise' : 'Paint a shape first';
  $('stale').hidden = !(trained && drawn && trained.version !== version);
  $('footnote').textContent = shownDrawing().every(points => points.length)
    ? 'Try 6 steps and press play to see the two methods part ways.'
    : 'Draw both classes to see guidance make a difference.';
}

/* ---------------------------------------------------------------- sampling controls */
function setGuidance(w: number): void {
  state.guidance = w;
  $('wVal').textContent = w.toFixed(1);
  $('wHint').textContent = w === 0 ? 'ignores class' : w < 1 ? 'weak' : w === 1 ? 'conditional' : w <= 2.5 ? 'guided' : 'extrapolating';
  for (const pane of panes) pane.markGuidance();
  settingChanged();
}

function setMix(mix: number): void {
  state.mix = mix;
  $('mixVal').textContent = mix === 0 ? 'A' : mix === 1 ? 'B' : mix.toFixed(2);
  $('mixVal').style.color = `rgb(${blendRGB(LIT, mix)})`;
  settingChanged();
}

function setSteps(steps: number): void {
  state.steps = steps;
  $('stepsVal').textContent = String(steps);
  settingChanged();
}

function settingChanged(): void {
  setProgress(1);
  sample();
}

for (const [id, set] of [['w', setGuidance], ['mix', setMix], ['steps', (v: number) => setSteps(STEP_CHOICES[v])]] as const) {
  const slider = $<HTMLInputElement>(id);
  slider.oninput = () => set(+slider.value);
  if (id !== 'w') slider.onchange = () => { if (state.phase !== 'running') refreshThumbnails(); };
}

for (const [sampler, title] of [['ddpm', 'Adds fresh noise at every step'], ['ddim', 'Same model, no added noise']] as const) {
  const b = document.createElement('button');
  b.textContent = sampler.toUpperCase();
  b.title = title;
  press(b, sampler === state.diffusionSampler);
  b.onclick = () => {
    state.diffusionSampler = sampler;
    for (const other of panes[1].tools.children) press(other, other === b);
    panes[1].dirty = true;
    panes[1].sample();
    if (state.phase !== 'running') panes[1].refreshThumbnails();
  };
  panes[1].tools.append(b);
}

/* ---------------------------------------------------------------- playback */
const time = $<HTMLInputElement>('time');

function setPlaying(on: boolean): void {
  state.playing = on;
  $('playIcon').setAttribute('d', on ? 'M8 5v14M16 5v14' : 'M7 5v14l11-7z');
}
function showProgress(progress: number): void {
  state.progress = progress;
  time.value = String(progress);
  $('stepLabel').textContent = `step ${Math.round(progress * state.steps)}/${state.steps}`;
  for (const pane of panes) pane.drawSchedule();
  redraw();
}
function setProgress(progress: number): void { setPlaying(false); showProgress(progress); }
function play(): void {
  if (state.playing) { setPlaying(false); return; }
  if (state.progress >= 1) showProgress(0);
  setPlaying(true);
}
$('playBtn').onclick = play;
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
  const key = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && key === 'z') { e.preventDefault(); easel.undo(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (key === '1') setTool('A');
  else if (key === '2') setTool('B');
  else if (key === 'e') setTool('erase');
  else if (key === '[' || key === ']') brush.value = String(easel.brush = clamp(easel.brush + (key === ']' ? 0.01 : -0.01), 0.01, 0.12));
  else if (key === 't' && !e.repeat && !$<HTMLButtonElement>('trainBtn').disabled) toggleTraining();
  else if (key === 'f') $('tField').click();
  else if (key === ' ' && !(e.target as Element).closest('button, input')) { e.preventDefault(); play(); }
});
document.addEventListener('visibilitychange', sample);

let last = performance.now();
function frame(now: number): void {
  const seconds = clamp((now - last) / 1000, 0, 0.1);
  last = now;
  if (state.playing) {
    const progress = Math.min(1, state.progress + seconds / REPLAY_SECONDS);
    if (progress >= 1) setPlaying(false);
    showProgress(progress);
  }
  for (const pane of panes) pane.frame(now, seconds);
  requestAnimationFrame(frame);
}

let resizing = 0;
new ResizeObserver(() => {
  clearTimeout(resizing);
  resizing = window.setTimeout(() => { easel.redraw(); for (const pane of panes) pane.drawStill(); }, 30);
}).observe(document.querySelector('main')!);

setGuidance(state.guidance);
setMix(state.mix);
setSteps(state.steps);
easel.redraw();
press($('presets').firstElementChild!, true);
refresh();
requestAnimationFrame(frame);
