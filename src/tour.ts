// The text of the tour: what each chapter says, given the current settings and results.
//
// House style: the reader is a statistician who has not worked with these methods. Name the quantity, the
// operation and the method (training, inference, sampling step, conditioning, velocity, noise), and give the
// formula where a formula is clearer. Repeat a noun instead of referring back with "it", "this" or "that".
// Networks predict; samplers move points and add noise. No metaphors and no slogans.
import { beat, GUIDED, isStale, state, twoClasses, type Chapter } from './state';
import { percent, type Pane } from './ui/pane';

export const CHAPTERS: { id: Chapter; name: string }[] = [
  { id: 'draw', name: 'Data' },
  { id: 'teach', name: 'Objective' },
  { id: 'train', name: 'Training' },
  { id: 'generate', name: 'Inference' },
  { id: 'speed', name: 'Steps' },
  { id: 'guide', name: 'Conditioning' },
  { id: 'explore', name: 'Explore' },
];

const NEXT: Record<Chapter, string> = {
  draw: 'Next: training objective',
  teach: 'Next: training',
  train: 'Next: inference',
  generate: 'Next: number of steps',
  speed: 'Next: conditioning',
  guide: 'Next: explore',
  explore: '',
};

/** The Conditioning chapter has three parts, so its button first moves through those. */
export const next = () => state.chapter !== 'guide' || !twoClasses() || beat() === 'guided' ? NEXT[state.chapter]
  : beat() === 'unconditional' ? `Next: class label ${asked()}` : `Next: guidance, w = ${GUIDED}`;

const asked = () => 'AB'[Math.round(state.mix)];
const inked = (name: string) => `class <span class="dot ${name.toLowerCase()}"></span><b>${name}</b>`;
const about = (step: number) => (Math.max(1, Math.round(step / 50)) * 50).toLocaleString();
const times = (ratio: number) => `${ratio < 4 ? +ratio.toFixed(1) : Math.round(ratio)}×`;
const weight = (w: number) => +w.toFixed(1);
const finished = () => state.phase === 'done' && !isStale();

export function story(): { headline: string; lead: string } {
  const { chapter, steps } = state;
  switch (chapter) {
    case 'draw': return {
      headline: 'Data: samples from a two-dimensional distribution',
      lead: 'A generative model is trained on samples from a distribution, and is then used to draw new samples from approximately the same distribution. For an image generator, each data point is an image. Here, each data point is a position in the plane.',
    };
    case 'teach': return {
      headline: 'Training objective: what each network learns to predict',
      lead: 'Each training example combines a data point x with Gaussian noise ε ~ N(0, I) at a random time t. The network receives the noisy point x<sub>t</sub> and the time t, and is trained by least squares to predict a target. The two methods use different noisy points and different targets.',
    };
    case 'train': return {
      headline: finished() ? 'Training results' : 'Training: fitting both networks',
      lead: `Both networks have the same architecture and train for 6,000 gradient steps on the same data, in batches of 256. ${finished()
        ? `The panels show 2,000 samples of class ${asked()} from each trained network.`
        : `During training, the panels show 2,000 samples of class ${asked()}, generated with the current weights.`}`,
    };
    case 'generate': return {
      headline: 'Inference: transforming Gaussian noise into samples',
      lead: `Both methods start from the same 2,000 draws from N(0, I) and use 50 sampling steps. Each step evaluates the trained network at the current points and moves the points. Both networks receive the class label ${asked()}.`,
    };
    case 'speed': return {
      headline: 'Inference cost: the number of sampling steps',
      lead: `Each sampling step evaluates the network once, so inference time is proportional to the number of steps. ${steps === 50
        ? 'Select fewer than 50 steps to compare the two methods at a lower cost.'
        : `Inference with ${steps} steps is about ${times(50 / steps)} faster than inference with 50 steps.`}`,
    };
    case 'guide':
      if (!twoClasses()) return {
        headline: 'Conditioning requires two classes',
        lead: 'The training data contains one class, so the class label carries no information. Add points of both classes in the Data chapter, or select an example, and train again.',
      };
      switch (beat()) {
        case 'unconditional': return {
          headline: 'Unconditional samples: no class label',
          lead: 'The class label is an input to both networks. During training, the label is hidden for 10% of the examples, so each network also learns to predict without a label. The samples below were generated without a label.',
        };
        case 'conditional': return {
          headline: `Conditional samples: class label ${asked()}`,
          lead: `Conditioning means giving the network the class label at every sampling step. The network weights and the starting noise are the same as for the unconditional samples. In an image generator, a text prompt takes the place of the class label.`,
        };
        case 'guided': return {
          headline: `Classifier-free guidance with weight w\u00a0=\u00a0${weight(state.guidance)}`,
          lead: `At each sampling step, the network predicts twice: without a label and with label ${asked()}. The sampler then uses the prediction <b>unconditional + w · (conditional − unconditional)</b>. With w > 1, the guided prediction lies beyond the conditional prediction.`,
        };
      }
    case 'explore': return {
      headline: 'Explore all settings',
      lead: 'Change the data, the number of sampling steps, the diffusion sampler, the class label or the guidance weight w. After changing the data, train both networks again.',
    };
  }
}

/** One or two sentences under each model. */
export function caption(pane: Pane): string {
  const flow = pane.method === 'flow', overlap = pane.match === null ? '' : `<b>${percent(pane.match)}</b>`;
  const path = pane.travel === null ? '' : ` The median path is <b>${times(pane.travel)}</b> as long as the straight line from start to end.`;
  switch (state.chapter) {
    case 'draw': return flow
      ? 'Flow matching trains a network to predict a velocity at every position and time. Moving points along the predicted velocity transforms Gaussian noise into samples from the data distribution.'
      : 'Diffusion trains a network to predict the Gaussian noise in a noisy data point. Removing the predicted noise in small steps transforms Gaussian noise into samples from the data distribution.';
    case 'teach': return flow
      ? 'The noisy point lies on the straight line between noise and data: <span class="eq">x<sub>t</sub> = t·x + (1 − t)·ε</span>. The target is the velocity along the line, <b class="eq">x − ε</b>.'
      : 'Each of 1,000 timesteps shrinks the point slightly and adds Gaussian noise. After t timesteps, <span class="eq">x<sub>t</sub> = √ᾱ<sub>t</sub>·x + √(1 − ᾱ<sub>t</sub>)·ε</span>, where ᾱ<sub>t</sub> decreases from 1 to nearly 0. The target is the standardized noise, <b>ε</b>.';
    case 'train':
      if (!pane.step || isStale() && state.phase !== 'running') return 'Not trained. The grey points are draws from N(0, I).';
      return overlap && `Overlap between samples and data: ${overlap}.${pane.passedAt === null ? '' : ` Overlap first reached 80% after about <b>${about(pane.passedAt)}</b> training steps.`}`;
    case 'generate':
      if (flow) return `The trained network v defines the differential equation <span class="eq">dx/dt = v(x, t)</span>. The sampler solves the equation from t = 0 to t = 1 with Euler steps.${path}`;
      return state.diffusionSampler === 'ddpm'
        ? `At each step, the DDPM sampler removes part of the predicted noise and then adds a smaller amount of new Gaussian noise.${path}`
        : `At each step, the DDIM sampler removes part of the predicted noise and adds no new noise. DDIM and DDPM use the same trained network.${path}`;
    case 'speed':
      return overlap && `Overlap with ${state.steps} ${flow ? 'Euler' : state.diffusionSampler.toUpperCase()} steps: ${overlap}.`;
    case 'guide': {
      if (!pane.scored || !twoClasses()) return '';
      const { on, guidance, mix } = pane.scored, name = 'AB'[mix], own = `<b>${percent(on[mix])}</b> of samples fall on ${inked(name)}`;
      switch (beat(guidance)) {
        case 'unconditional': return `Without a label, <b>${percent(on[0])}</b> of samples fall on ${inked('A')} and <b>${percent(on[1])}</b> fall on ${inked('B')}.`;
        case 'conditional': return guidance === 1 ? `With label ${name}, ${own}.` : `With w = ${weight(guidance)}, ${own}.`;
        case 'guided': {
          const before = pane.plainMatch[mix], drops = before !== null && pane.match !== null && pane.match < before - 0.02;
          return `With w = ${weight(guidance)}, ${own}. Overlap with the data of class ${name} ${drops ? `decreases from ${percent(before)} at w = 1 to ${overlap}` : `is ${overlap}`}.`;
        }
      }
    }
    case 'explore': return '';
  }
}

/** The main result of the chapter. */
export function takeaway(flow: Pane, diffusion: Pane, speed: string): string {
  switch (state.chapter) {
    case 'draw': return 'For both methods, inference starts from draws from N(0, I), shown in grey. The next chapters compare the training objectives, the number of training steps and the number of sampling steps.';
    case 'teach': return 'Both objectives are least-squares regressions, so the optimal network predicts a conditional mean: <span class="eq">E[x − ε | x<sub>t</sub>]</span> for flow matching and <span class="eq">E[ε | x<sub>t</sub>]</span> for diffusion.';
    case 'train': {
      if (!finished()) return '';
      const reached = (name: string, step: number | null) => step ? `${name} reached 80% overlap after about ${about(step)} training steps` : `${name} did not reach 80% overlap`;
      return `In this run, ${reached('flow matching', flow.passedAt)}, and ${reached('diffusion', diffusion.passedAt)}.`;
    }
    case 'generate': return state.diffusionSampler === 'ddpm'
      ? 'Flow matching inference is deterministic given the starting noise. DDPM inference is stochastic, because the sampler adds new Gaussian noise at every step.'
      : 'Flow matching and DDIM inference are both deterministic given the starting noise. DDPM inference is stochastic.';
    case 'speed': return speed;
    case 'guide': return !twoClasses() ? '' : {
      unconditional: 'Without a class label, the network samples from the marginal distribution p(x), which includes both classes.',
      conditional: `With a class label, the same network samples from the conditional distribution p(x | class ${asked()}).`,
      guided: 'Guidance with w > 1 distorts the conditional distribution and reduces the diversity of the samples. Image generators accept lower diversity in exchange for images that follow the prompt more closely.',
    }[beat()];
    case 'explore': return '';
  }
}
