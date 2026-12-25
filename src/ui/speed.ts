// Quality against number of sampling steps, the payoff of the comparison.
import type { Sampler } from '../math/schedule';
import { BONE, clamp, clear } from './canvas';

export const SPEED_STEPS = [50, 30, 20, 14, 10, 8, 6, 4];
export type Sweep = Record<Sampler, number[]>;       // match at each of SPEED_STEPS

const LINES: { sampler: Sampler; name: string; ink: string; dash: number[]; width: number }[] = [
  { sampler: 'ddim', name: 'Diffusion, DDIM', ink: 'rgba(168,162,148,0.8)', dash: [5, 4], width: 1.6 },
  { sampler: 'ddpm', name: 'Diffusion, DDPM', ink: 'rgb(168,162,148)', dash: [], width: 1.8 },
  { sampler: 'euler', name: 'Flow matching', ink: `rgb(${BONE})`, dash: [], width: 2.6 },
];

/** The fewest steps that reach a given match and hold it at every higher step count. */
export function stepsToReach(bar: number, matches: number[]): number | null {
  let fewest: number | null = null;
  for (let i = 0; i < SPEED_STEPS.length && matches[i] >= bar; i++) fewest = SPEED_STEPS[i];
  return fewest;
}

export class SpeedChart {
  sweep: Sweep | null = null;
  current = 50;
  private hover: number | null = null;

  constructor(private readonly canvas: HTMLCanvasElement, private readonly tip: HTMLElement) {
    canvas.addEventListener('pointermove', e => { this.hover = e.clientX - canvas.getBoundingClientRect().left; this.draw(); });
    canvas.addEventListener('pointerleave', () => { this.hover = null; this.draw(); });
  }

  draw(): void {
    const { canvas, tip, sweep } = this;
    if (!canvas.clientWidth) return;
    const { ctx, W, H, dpr } = clear(canvas);
    const left = 34 * dpr, right = W - 116 * dpr, top = 8 * dpr, bottom = H - 20 * dpr;
    // evenly spaced ratios: going from 50 to 25 steps matters as much as from 10 to 5
    const X = (steps: number) => left + Math.log(50 / steps) / Math.log(50 / 4) * (right - left);
    const Y = (match: number) => bottom - match * (bottom - top);
    ctx.font = `${10.5 * dpr}px ui-monospace, Menlo, monospace`;
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'right';
    for (const v of [0, 0.5, 1]) {
      ctx.fillStyle = `rgba(${BONE},${v ? 0.08 : 0.2})`;
      ctx.fillRect(left, Y(v), right - left, dpr);
      ctx.fillStyle = '#827d73';
      ctx.fillText(`${v * 100}%`, left - 6 * dpr, Y(v));
    }
    ctx.textAlign = 'center';
    for (const steps of SPEED_STEPS) {
      ctx.fillStyle = steps === this.current ? `rgb(${BONE})` : '#827d73';
      const roomy = steps === 50 && W > 560 * dpr;
      ctx.fillText(roomy ? '50 steps' : String(steps), roomy ? X(steps) + 14 * dpr : X(steps), H - 7 * dpr);
    }
    ctx.fillStyle = `rgba(${BONE},0.35)`;
    ctx.fillRect(X(this.current), top, dpr, bottom - top);
    tip.hidden = true;
    if (!sweep) return;

    const labels = LINES.map(line => ({ ...line, y: Y(sweep[line.sampler][SPEED_STEPS.length - 1]) })).sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 14 * dpr);
    const over = labels[labels.length - 1].y - (bottom - 2 * dpr);
    if (over > 0) for (let i = labels.length - 1, limit = bottom - 2 * dpr; i >= 0; i--, limit -= 14 * dpr) labels[i].y = Math.min(labels[i].y, limit);
    for (const { sampler, ink, dash, width } of LINES) {
      ctx.strokeStyle = ctx.fillStyle = ink;
      ctx.lineWidth = width * dpr;
      ctx.lineJoin = 'round';
      ctx.setLineDash(dash.map(d => d * dpr));
      ctx.beginPath();
      sweep[sampler].forEach((match, i) => ctx.lineTo(X(SPEED_STEPS[i]), Y(match)));
      ctx.stroke();
      ctx.setLineDash([]);
      const at = SPEED_STEPS.indexOf(this.current);
      if (at >= 0) { ctx.beginPath(); ctx.arc(X(this.current), Y(sweep[sampler][at]), 3.5 * dpr, 0, 6.2832); ctx.fill(); }
    }
    ctx.textAlign = 'left';
    ctx.font = `${11.5 * dpr}px system-ui, sans-serif`;
    for (const { name, ink, y } of labels) { ctx.fillStyle = ink; ctx.fillText(name, right + 10 * dpr, y); }

    if (this.hover === null) return;
    const near = SPEED_STEPS.reduce((a, b) => Math.abs(X(b) - this.hover! * dpr) < Math.abs(X(a) - this.hover! * dpr) ? b : a), i = SPEED_STEPS.indexOf(near);
    ctx.fillStyle = `rgba(${BONE},0.35)`;
    ctx.fillRect(X(near), top, dpr, bottom - top);
    tip.hidden = false;
    tip.textContent = [`${near} steps`, ...[...LINES].reverse().map(l => `${Math.round(sweep[l.sampler][i] * 100)}%  ${l.name}`)].join('\n');
    tip.style.left = `${clamp(X(near) / dpr + 10, 0, canvas.clientWidth - tip.offsetWidth)}px`;
  }
}
