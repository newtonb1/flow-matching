// How well a set of particles matches a drawing.

export const VIEW = 1.2;                 // every canvas shows [-VIEW, VIEW]; drawings live in [-1, 1]
const NEAR = 0.06;                       // a particle this close to a drawn point counts as on the shape
const CELLS = 44;                        // lookup grid of NEAR-sized cells, a little larger than the view
const BINS = 30;

export interface Score {
  /** Share of particles on each class's drawing. */
  on: [number, number];
  /** Overlap between the particles' density and each drawing's, 0 to 1. Null if that class is empty. */
  match: [number | null, number | null];
}

function cellOf(x: number, y: number): number {
  const i = Math.floor(x / NEAR) + CELLS / 2, j = Math.floor(y / NEAR) + CELLS / 2;
  return i >= 0 && j >= 0 && i < CELLS && j < CELLS ? j * CELLS + i : -1;
}

class Lookup {
  private readonly cells: number[][] = Array.from({ length: CELLS * CELLS }, () => []);

  constructor(points: ArrayLike<number>) {
    for (let i = 0; i < points.length; i += 2) {
      const c = cellOf(points[i], points[i + 1]);
      if (c >= 0) this.cells[c].push(points[i], points[i + 1]);
    }
  }

  /** Squared distance to the closest point, or Infinity if none is within one cell. */
  distance2(x: number, y: number): number {
    const c = cellOf(x, y);
    let best = Infinity;
    if (c < 0) return best;
    for (let dj = -CELLS; dj <= CELLS; dj += CELLS) for (let di = -1; di <= 1; di++) {
      const cell = this.cells[c + dj + di];
      if (!cell) continue;
      for (let k = 0; k < cell.length; k += 2) {
        const d = (cell[k] - x) ** 2 + (cell[k + 1] - y) ** 2;
        if (d < best) best = d;
      }
    }
    return best;
  }
}

/** Soft-binned histogram over the view, summing to 1 for points inside it. */
function density(points: ArrayLike<number>): Float32Array {
  const d = new Float32Array(BINS * BINS), n = points.length / 2, size = 2 * VIEW / BINS;
  for (let i = 0; i < points.length; i += 2) {
    const u = (points[i] + VIEW) / size - 0.5, v = (points[i + 1] + VIEW) / size - 0.5;
    const x = Math.floor(u), y = Math.floor(v), fx = u - x, fy = v - y;
    for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
      if (x + dx < 0 || x + dx >= BINS || y + dy < 0 || y + dy >= BINS) continue;
      d[(y + dy) * BINS + x + dx] += (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) / n;
    }
  }
  return d;
}

export class Target {
  private readonly lookups: Lookup[];
  private readonly densities: (Float32Array | null)[];

  constructor(classes: readonly ArrayLike<number>[]) {
    this.lookups = classes.map(points => new Lookup(points));
    this.densities = classes.map(points => points.length ? density(points) : null);
  }

  score(particles: Float32Array): Score {
    const n = particles.length / 2, on: [number, number] = [0, 0];
    for (let i = 0; i < n; i++) {
      const a = this.lookups[0].distance2(particles[i * 2], particles[i * 2 + 1]);
      const b = this.lookups[1].distance2(particles[i * 2], particles[i * 2 + 1]);
      if (Math.min(a, b) <= NEAR * NEAR) on[a <= b ? 0 : 1] += 1 / n;
    }
    const own = density(particles);
    const match = this.densities.map(d => d && d.reduce((sum, v, k) => sum + Math.min(v, own[k]), 0));
    return { on, match: match as Score['match'] };
  }
}
