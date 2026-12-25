// When things happen. Flow matching and diffusion each have their own clock;
// both are driven here by p, the fraction of sampling steps already taken.

export type Method = 'flow' | 'diffusion';
export type Sampler = 'euler' | 'ddpm' | 'ddim';

/** Diffusion timesteps in training, as in the DDPM paper. */
export const TIMESTEPS = 1000;

/** alphaBar[k]: share of signal variance left after k noising steps, for betas rising linearly 1e-4 to 0.02. */
export const alphaBar: Float64Array = (() => {
  const a = new Float64Array(TIMESTEPS + 1);
  a[0] = 1;
  for (let k = 1; k <= TIMESTEPS; k++)
    a[k] = a[k - 1] * (1 - (1e-4 + (0.02 - 1e-4) * (k - 1) / (TIMESTEPS - 1)));
  return a;
})();

/**
 * How much noise time is left: 1 at pure noise, 0 at data. The power bunches steps towards the end,
 * where detail forms. With even spacing, diffusion does far worse at low step counts, so both methods
 * use this to keep the comparison fair.
 */
export const remaining = (p: number): number => Math.pow(1 - p, 1.5);

/** Flow time: 0 at noise, 1 at data. */
export const flowTime = (p: number): number => 1 - remaining(p);

/** Diffusion timestep: TIMESTEPS at noise, 0 at data. */
export const timestep = (p: number): number => Math.round(TIMESTEPS * remaining(p));

/** The signal and noise weights each method mixes at this point of the run. */
export function blend(method: Method, p: number): [signal: number, noise: number] {
  if (method === 'flow') return [flowTime(p), remaining(p)];
  const a = alphaBar[timestep(p)];
  return [Math.sqrt(a), Math.sqrt(1 - a)];
}
