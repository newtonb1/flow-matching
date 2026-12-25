// Draws thousands of particles and their paths with WebGL.
import { VIEW } from '../scoring';
import { pixelRatio, type RGB } from './canvas';

interface Program { program: WebGLProgram; uniform: Record<string, WebGLUniformLocation> }
interface Vertices { array: WebGLVertexArrayObject; buffer: WebGLBuffer }

export interface Look {
  /** Consecutive runs of particles, each in its own colour. */
  groups: { color: RGB; count: number }[];
  /** Not trained yet: dimmer, and without paths. */
  idle: boolean;
  paths: boolean;
  /** Share of the run to show. */
  progress: number;
}

export class ParticleView {
  readonly supported: boolean;
  private readonly gl: WebGL2RenderingContext | null;
  private readonly heads: Float32Array;
  private dots!: Program;
  private lines!: Program;
  private headVertices!: Vertices;
  private pathVertices!: Vertices;
  private pathsStale = true;

  /** `positions` holds every particle at every frame, frame by frame, and is read again on each draw. */
  constructor(private readonly canvas: HTMLCanvasElement, private readonly positions: Float32Array,
    private readonly count: number, private readonly frames: number, onRestored: () => void) {
    this.heads = new Float32Array(count * 2);
    this.gl = canvas.getContext('webgl2', { antialias: true, premultipliedAlpha: true });
    this.supported = !!this.gl;
    if (this.gl) this.setUp(this.gl);
    canvas.addEventListener('webglcontextlost', e => e.preventDefault());
    canvas.addEventListener('webglcontextrestored', () => { this.setUp(this.gl!); onRestored(); });
  }

  positionsChanged(): void { this.pathsStale = true; }

  private setUp(gl: WebGL2RenderingContext): void {
    const scale = VIEW.toFixed(3);
    this.dots = compile(gl,
      `in vec2 position; uniform float size;
       void main() { gl_Position = vec4(position / ${scale}, 0, 1); gl_PointSize = size; }`,
      `uniform vec4 color; uniform float soft; out vec4 result;
       void main() {
         float r = length(gl_PointCoord - 0.5) * 2.0;
         float a = color.a * (1.0 - smoothstep(1.0 - soft, 1.0, r));
         result = vec4(color.rgb * a, a);
       }`);
    this.lines = compile(gl,
      `in vec2 position; uniform float head, boost; out float fade;
       void main() {
         float frame = float(gl_VertexID / ${this.count}), u = frame / ${this.frames}.0;
         fade = u * u * u + boost * smoothstep(head - 10.0, head, frame);
         gl_Position = vec4(position / ${scale}, 0, 1);
       }`,
      `uniform vec4 color; in float fade; out vec4 result;
       void main() { float a = color.a * fade; result = vec4(color.rgb * a, a); }`);
    // Segments are ordered frame by frame, so drawing the first part draws every path up to a time.
    const segments = new Uint32Array(this.frames * this.count * 2);
    for (let f = 0, k = 0; f < this.frames; f++)
      for (let p = 0; p < this.count; p++) { segments[k++] = f * this.count + p; segments[k++] = (f + 1) * this.count + p; }
    this.pathVertices = vertices(gl, this.positions, segments);
    this.headVertices = vertices(gl, this.heads);
    this.pathsStale = true;
  }

  draw({ groups, idle, paths, progress }: Look): void {
    const { gl, canvas, count, frames, positions, heads } = this;
    if (!gl) return;
    const dpr = pixelRatio(), size = Math.max(1, Math.round(canvas.clientWidth * dpr));
    if (canvas.width !== size) canvas.width = canvas.height = size;
    gl.viewport(0, 0, size, size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    const [r, g, b] = groups[0].color.map(v => v / 255), head = progress * frames, unit = size / 600;

    if (paths && !idle && head > 0.5) {
      const { program, uniform } = this.lines;
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(program);
      gl.bindVertexArray(this.pathVertices.array);
      if (this.pathsStale) {
        gl.bindBuffer(gl.ARRAY_BUFFER, this.pathVertices.buffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
        this.pathsStale = false;
      }
      gl.uniform1f(uniform.head, head);
      gl.uniform1f(uniform.boost, progress < 1 ? 1.6 : 0.2);       // comet tails in motion, quiet at rest
      gl.uniform4f(uniform.color, r, g, b, 0.012 * dpr);           // lines are one device pixel wide
      gl.drawElements(gl.LINES, Math.floor(head) * count * 2, gl.UNSIGNED_INT, 0);
    }

    const low = Math.min(frames - 1, Math.floor(head)), along = head - low;
    for (let k = 0; k < count * 2; k++) {
      const from = positions[low * count * 2 + k];
      heads[k] = from + (positions[(low + 1) * count * 2 + k] - from) * along;
    }
    const { program, uniform } = this.dots;
    gl.useProgram(program);
    gl.bindVertexArray(this.headVertices.array);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.headVertices.buffer);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, heads);
    const inGroups = (alpha: number) => {
      let first = 0;
      for (const { color, count: some } of groups) {
        gl.uniform4f(uniform.color, color[0] / 255, color[1] / 255, color[2] / 255, alpha);
        gl.drawArrays(gl.POINTS, first, some);
        first += some;
      }
    };
    gl.blendFunc(gl.ONE, gl.ONE);                                  // faint halo
    gl.uniform1f(uniform.size, 9 * unit);
    gl.uniform1f(uniform.soft, 1);
    inGroups(idle ? 0.015 : 0.035);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);                  // crisp core
    gl.uniform1f(uniform.size, Math.max(2, 3.4 * unit));
    gl.uniform1f(uniform.soft, 0.5);
    inGroups(idle ? 0.55 : 0.9);
    gl.bindVertexArray(null);
  }
}

function compile(gl: WebGL2RenderingContext, vertex: string, fragment: string): Program {
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]] as const) {
    const shader = gl.createShader(type)!;
    gl.shaderSource(shader, `#version 300 es\nprecision highp float;\n${source}`);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(shader) ?? 'shader error');
    gl.attachShader(program, shader);
  }
  gl.bindAttribLocation(program, 0, 'position');
  gl.linkProgram(program);
  const uniform: Program['uniform'] = {};
  for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
    const { name } = gl.getActiveUniform(program, i)!;
    uniform[name] = gl.getUniformLocation(program, name)!;
  }
  return { program, uniform };
}

function vertices(gl: WebGL2RenderingContext, data: Float32Array, indices?: Uint32Array): Vertices {
  const array = gl.createVertexArray()!, buffer = gl.createBuffer()!;
  gl.bindVertexArray(array);
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  if (indices) {
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  }
  gl.bindVertexArray(null);
  return { array, buffer };
}
