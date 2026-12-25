import { VIEW } from '../scoring';
import type { Drawing } from '../shapes';

export type RGB = [number, number, number];
export const INK: [RGB, RGB] = [[201, 138, 46], [91, 143, 199]];       // class A ochre, class B steel blue
export const LIT: [RGB, RGB] = [[236, 176, 88], [132, 178, 230]];      // the same hues, brighter, for particles
export const BONE = '227,218,201';
export const WELL = '#1d1d1c';

export const clamp = (v: number, low: number, high: number) => Math.max(low, Math.min(high, v));
export const blendRGB = ([a, b]: [RGB, RGB], mix: number) => a.map((v, k) => Math.round(v + (b[k] - v) * mix)) as RGB;
export const pixelRatio = () => Math.min(devicePixelRatio || 1, 2);
export const toX = (x: number, size: number) => (x / VIEW + 1) * size / 2;
export const toY = (y: number, size: number) => (1 - y / VIEW) * size / 2;

export interface Surface { ctx: CanvasRenderingContext2D; W: number; H: number; dpr: number }

/** Matches the canvas to its size on screen, clears it, and returns what is needed to draw. */
export function clear(canvas: HTMLCanvasElement): Surface {
  const dpr = pixelRatio();
  const W = Math.max(1, Math.round(canvas.clientWidth * dpr)), H = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d')!;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, W, H);
  return { ctx, W, H, dpr };
}

/** A faint frame around the paintable square, and its two axes. */
export function paintFrame({ ctx, W, dpr }: Surface): void {
  const low = toX(-1, W), high = toX(1, W), mid = toX(0, W);
  ctx.lineWidth = dpr;
  ctx.strokeStyle = `rgba(${BONE},0.08)`;
  ctx.strokeRect(low, low, high - low, high - low);
  ctx.strokeStyle = `rgba(${BONE},0.045)`;
  ctx.beginPath();
  ctx.moveTo(mid, low); ctx.lineTo(mid, high);
  ctx.moveTo(low, mid); ctx.lineTo(high, mid);
  ctx.stroke();
}

/** Class B first, so that A stays visible where they overlap. */
export function paintDrawing({ ctx, W }: Surface, drawing: Drawing, alpha: number, radius: number, solid = false): void {
  for (const c of [1, 0]) {
    const points = drawing[c];
    ctx.fillStyle = `rgba(${INK[c]},${alpha})`;
    ctx.beginPath();
    for (let i = 0; i < points.length; i += 2) {
      const x = toX(points[i], W), y = toY(points[i + 1], W);
      if (!solid) ctx.beginPath();          // separate dots, so that density shows
      else ctx.moveTo(x + radius, y);       // one path, which is much faster while painting
      ctx.arc(x, y, radius, 0, 6.2832);
      if (!solid) ctx.fill();
    }
    if (solid) ctx.fill();
  }
}

/** Where the curve of a bent arrow is pulled towards. `bow` is how far sideways, as a share of the arrow's length. */
export const bend = (x0: number, y0: number, x1: number, y1: number, bow: number): [number, number] =>
  [(x0 + x1) / 2 - (y1 - y0) * bow, (y0 + y1) / 2 + (x1 - x0) * bow];

export function arrow(ctx: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, color: string, width: number, head: number, bow = 0): void {
  const length = Math.hypot(x1 - x0, y1 - y0);
  if (length < 1) return;
  const [cx, cy] = bend(x0, y0, x1, y1, bow), reach = Math.hypot(x1 - cx, y1 - cy);
  const ux = (x1 - cx) / reach, uy = (y1 - cy) / reach, h = Math.min(head, length * 0.6);
  ctx.strokeStyle = ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath(); ctx.moveTo(x0, y0); ctx.quadraticCurveTo(cx, cy, x1 - ux * h * 0.8, y1 - uy * h * 0.8); ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - ux * h - uy * h * 0.5, y1 - uy * h + ux * h * 0.5);
  ctx.lineTo(x1 - ux * h + uy * h * 0.5, y1 - uy * h - ux * h * 0.5);
  ctx.fill();
}

/** Where a pointer event falls, in drawing coordinates and in CSS pixels. */
export function locate(e: PointerEvent, el: HTMLElement) {
  const r = el.getBoundingClientRect();
  return {
    x: ((e.clientX - r.left) / r.width * 2 - 1) * VIEW,
    y: (1 - (e.clientY - r.top) / r.height * 2) * VIEW,
    left: e.clientX - r.left, top: e.clientY - r.top, size: r.width,
  };
}
