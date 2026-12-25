// The drawing canvas: two brushes, erase and undo.
import { state } from '../state';
import { VIEW } from '../scoring';
import type { Drawing } from '../shapes';
import { clamp, clear, locate, paintDrawing, paintFrame } from './canvas';

export type Tool = 'A' | 'B';
const MOST_POINTS = 8000;               // per class; beyond it, random old points make way
const UNDO_LEVELS = 40;

export class Easel {
  tool: Tool = 'A';
  brush = 0.026;
  private on = true;
  /** True while a stroke is being made. */
  busy = false;
  private last: { x: number; y: number } | null = null;
  private readonly history: Drawing[] = [];

  constructor(private readonly canvas: HTMLCanvasElement, private readonly ring: HTMLElement, private readonly onChange: () => void) {
    canvas.addEventListener('pointerdown', e => {
      if (e.button !== 0 || !this.on) return;
      canvas.setPointerCapture(e.pointerId);
      this.remember();
      this.busy = true;
      this.last = null;
      this.moveRing(e);
      this.paint(e);
    });
    canvas.addEventListener('pointermove', e => { if (this.on) this.moveRing(e); if (this.busy) this.paint(e); });
    canvas.addEventListener('pointerleave', () => { ring.style.display = 'none'; });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture'] as const)
      canvas.addEventListener(type, () => { if (this.busy) { this.busy = false; onChange(); } });
  }

  get enabled(): boolean { return this.on; }
  set enabled(on: boolean) {
    this.on = on;
    this.canvas.style.cursor = on ? 'none' : 'default';
    this.ring.style.display = 'none';
  }

  get canUndo(): boolean { return this.history.length > 0; }

  undo(): void {
    const previous = this.history.pop();
    if (previous) { state.drawing = previous; this.onChange(); }
  }

  replace(drawing: Drawing): void {
    if (state.drawing.some(p => p.length)) this.remember();
    state.drawing = drawing;
    this.onChange();
  }

  wipe(...classes: number[]): void {
    if (classes.some(c => state.drawing[c].length))
      this.replace(state.drawing.map((points, c) => classes.includes(c) ? [] : points) as Drawing);
  }

  redraw(): void {
    const surface = clear(this.canvas);
    paintFrame(surface);
    paintDrawing(surface, state.drawing, 0.9, Math.max(1.3, surface.W / 330), true);
  }

  private remember(): void {
    this.history.push([state.drawing[0].slice(), state.drawing[1].slice()]);
    if (this.history.length > UNDO_LEVELS) this.history.shift();
  }

  private moveRing(e: PointerEvent): void {
    const { left, top, size } = locate(e, this.canvas);
    const d = `${this.brush / VIEW * size}px`;
    Object.assign(this.ring.style, { display: 'block', left: `${left}px`, top: `${top}px`, width: d, height: d });
  }

  private paint(e: PointerEvent): void {
    const to = locate(e, this.canvas), from = this.last ?? to;
    const distance = Math.hypot(to.x - from.x, to.y - from.y);
    const spacing = Math.max(0.01, this.brush * 0.45);
    if (this.last && distance < spacing) return;
    const marks = Math.max(1, Math.ceil(distance / spacing));
    for (let i = 1; i <= marks; i++) {
      const x = from.x + (to.x - from.x) * i / marks, y = from.y + (to.y - from.y) * i / marks;
      this.dab(state.drawing[this.tool === 'A' ? 0 : 1], x, y, this.last ? 4 : 14);
    }
    this.last = to;
    this.onChange();
  }

  private dab(points: number[], x: number, y: number, count: number): void {
    for (let i = 0; i < count; i++) {
      const angle = Math.random() * 6.2832, r = this.brush * Math.sqrt(Math.random());
      const at = points.length < MOST_POINTS * 2 ? points.length : (Math.random() * MOST_POINTS | 0) * 2;
      points[at] = clamp(x + r * Math.cos(angle), -1, 1);
      points[at + 1] = clamp(y + r * Math.sin(angle), -1, 1);
    }
  }
}
