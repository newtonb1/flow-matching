import { randn } from './math/random';

/** Points of each class, as x, y, x, y, … in [-1, 1]. */
export type Drawing = [number[], number[]];

const TAU = 2 * Math.PI;
const WOBBLE = 0.008;

function line(to: number[], x0: number, y0: number, x1: number, y1: number, n: number): void {
  for (let i = 0; i < n; i++) {
    const u = (i + Math.random()) / n;
    to.push(x0 + (x1 - x0) * u + WOBBLE * randn(), y0 + (y1 - y0) * u + WOBBLE * randn());
  }
}

function arc(to: number[], cx: number, cy: number, r: number, from: number, until: number, n: number): void {
  for (let i = 0; i < n; i++) {
    const a = from + (until - from) * (i + 0.5) / n;
    to.push(cx + r * Math.cos(a) + WOBBLE * randn(), cy + r * Math.sin(a) + WOBBLE * randn());
  }
}

export const SHAPES: { name: string; hint: string; make: () => Drawing }[] = [
  {
    name: 'Ring', hint: 'A ring, with a blob inside',
    make() {
      const a: number[] = [], b: number[] = [];
      for (let i = 0; i < 1200; i++) {
        a.push(0.55 * Math.cos(TAU * i / 1200), 0.55 * Math.sin(TAU * i / 1200));
        b.push(0.11 * randn(), 0.11 * randn());
      }
      return [a, b];
    },
  },
  {
    name: 'Moons', hint: 'Two interlocking half circles',
    make() {
      const a: number[] = [], b: number[] = [];
      arc(a, -0.27, -0.1, 0.55, 0, Math.PI, 900);
      arc(b, 0.27, 0.17, 0.55, Math.PI, TAU, 900);
      return [a, b];
    },
  },
  {
    name: 'Spirals', hint: 'Two interleaved spirals',
    make() {
      const out: Drawing = [[], []];
      out.forEach((to, c) => {
        for (let i = 0; i < 1400; i++) {
          const u = Math.sqrt((i + Math.random()) / 1400);
          const angle = u * 3.2 * Math.PI + c * Math.PI, r = 0.08 + 0.78 * u;
          to.push(r * Math.cos(angle) + WOBBLE * randn(), r * Math.sin(angle) + WOBBLE * randn());
        }
      });
      return out;
    },
  },
  {
    name: 'Smiley', hint: 'Face outline and features',
    make() {
      const a: number[] = [], b: number[] = [];
      arc(a, 0, 0, 0.78, 0, TAU, 1400);
      arc(b, -0.28, 0.26, 0.09, 0, TAU, 160);
      arc(b, 0.28, 0.26, 0.09, 0, TAU, 160);
      arc(b, 0, 0.02, 0.46, Math.PI * 1.18, Math.PI * 1.82, 500);
      return [a, b];
    },
  },
  {
    name: 'Letters', hint: 'The letters A and B',
    make() {
      const a: number[] = [], b: number[] = [];
      line(a, -0.82, -0.5, -0.5, 0.5, 350);
      line(a, -0.5, 0.5, -0.18, -0.5, 350);
      line(a, -0.69, -0.12, -0.31, -0.12, 150);
      line(b, 0.22, -0.5, 0.22, 0.5, 340);
      line(b, 0.22, 0.5, 0.48, 0.5, 90);
      line(b, 0.22, 0.02, 0.48, 0.02, 90);
      line(b, 0.22, -0.5, 0.48, -0.5, 90);
      arc(b, 0.48, 0.26, 0.24, -Math.PI / 2, Math.PI / 2, 260);
      arc(b, 0.48, -0.24, 0.26, -Math.PI / 2, Math.PI / 2, 280);
      return [a, b];
    },
  },
];
