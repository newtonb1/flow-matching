// The words of the tour: what each chapter says, given where things stand.
//
// House style: balanced, leaning towards verbs. Say who does what ("the model adds noise") rather than
// "noise is added" or "the addition of noise", but keep a noun where it names something the reader
// has already seen. No term appears before the thing it names, except from statistics: the readers know
// it, so call Gaussian noise Gaussian noise.
import { beat, isStale, state, twoClasses, type Chapter } from './state';
import { percent, type Pane } from './ui/pane';

export const CHAPTERS: { id: Chapter; name: string }[] = [
  { id: 'draw', name: 'Draw' },
  { id: 'teach', name: 'Teach' },
  { id: 'train', name: 'Train' },
  { id: 'generate', name: 'Generate' },
  { id: 'speed', name: 'Speed' },
  { id: 'guide', name: 'Guide' },
  { id: 'explore', name: 'Explore' },
];

const NEXT: Record<Chapter, string> = {
  draw: 'Next: teach them',
  teach: 'Next: train them',
  train: 'Next: watch them draw',
  generate: 'Next: make them hurry',
  speed: 'Next: tell them what to draw',
  guide: 'Next: try it yourself',
  explore: '',
};

/** The Guide chapter takes three steps, so its button first moves through those. */
export const next = () => state.chapter !== 'guide' || !twoClasses() || beat() === 'pushed' ? NEXT[state.chapter]
  : beat() === 'nothing' ? `Next: ask for ${asked()}` : 'Next: push harder';

const asked = () => 'AB'[Math.round(state.mix)];
const inked = (name: string) => `<span class="dot ${name.toLowerCase()}"></span><b>${name}</b>`;
const about = (step: number) => (Math.max(1, Math.round(step / 50)) * 50).toLocaleString();
const times = (ratio: number) => `${ratio < 4 ? +ratio.toFixed(1) : Math.round(ratio)}×`;
const finished = () => state.phase === 'done' && !isStale();

export function story(): { headline: string; lead: string } {
  const { chapter, steps } = state;
  switch (chapter) {
    case 'draw': return {
      headline: 'Can a model learn to draw this?',
      lead: 'Two models start with random dots and learn to move them until they form your drawing.',
    };
    case 'teach': return {
      headline: 'Each model learns by watching the drawing fall apart',
      lead: 'Once a model can undo that, it can start from random dots and build the drawing. The two models watch it fall apart in different ways.',
    };
    case 'train': return finished() ? {
      headline: 'Both models can now draw it',
      lead: 'They had the same amount of practice, but look at how soon each one got there.',
    } : {
      headline: 'Now both models practice',
      lead: 'Each model sees dots that have strayed from the drawing and practices sending them back. The dots below show how well it can draw so far.',
    };
    case 'generate': return {
      headline: 'Watch each model draw',
      lead: 'Both start with the same random dots and take 50 small steps to move them into place.',
    };
    case 'speed': return {
      headline: 'What happens when they have to hurry?',
      lead: steps === 50 ? 'Every step costs computing time. Cut the 50 steps to 10, 6 or 4 and see who can still draw.'
        : `Every step costs computing time. With ${steps} steps instead of 50, a model finishes about ${times(50 / steps)} faster.`,
    };
    case 'guide':
      if (!twoClasses()) return {
        headline: 'Guidance needs two classes to choose between',
        lead: 'Your drawing has only one. Go back to Draw, paint in both colours or pick an example, then train again.',
      };
      switch (beat()) {
        case 'nothing': return {
          headline: 'What do they draw when nobody asks for anything?',
          lead: 'Your drawing has two classes, A and B. We haven’t told the models which one to draw, so they draw both.',
        };
        case 'told': return {
          headline: `Now we tell them to draw ${asked()}`,
          lead: 'This is called conditioning. Same model, same starting dots, but knowing the class changes where it sends each one.',
        };
        case 'pushed': return {
          headline: 'Guidance pushes past the model’s own answer',
          lead: `It asks the model twice, told nothing and told ${asked()}, and stretches the difference ${+state.guidance.toFixed(1)}×. Image generators do this with prompts.`,
        };
      }
    case 'explore': return {
      headline: 'Try it yourself',
      lead: 'Change the drawing or any setting and see what happens. Turn up the guidance to make a model stick harder to the colour you ask for.',
    };
  }
}

/** One or two sentences under each model. */
export function caption(pane: Pane): string {
  const flow = pane.method === 'flow', match = pane.match === null ? '' : percent(pane.match);
  const travel = pane.travel === null ? '' : ` A typical dot travels <b>${times(pane.travel)}</b> the shortest distance.`;
  switch (state.chapter) {
    case 'draw': return flow ? 'Flow matching is the newer method.' : 'Diffusion powers many of today’s image generators.';
    case 'teach': return flow
      ? 'Each dot slides straight to a random spot. The model learns to answer: <b>Which way is the drawing, and how far?</b>'
      : 'Each timestep adds random Gaussian noise to every dot. The model learns to answer: <b>What noise was added?</b>';
    case 'train':
      if (!pane.step || isStale() && state.phase !== 'running') return 'This model has not seen the drawing yet.';
      if (pane.passedAt === null) return match ? `Still learning, with a match of ${match} so far.` : 'Still learning.';
      return `It drew the shape well <b>after about ${about(pane.passedAt)} steps</b>${match && ` and now reaches a match of ${match}`}.`;
    case 'generate':
      if (flow) return `The dots head almost straight for the drawing.${travel}`;
      return state.diffusionSampler === 'ddpm' ? `The dots stagger, because the model adds fresh noise at every step.${travel}`
        : `The same model, but now it adds no noise, so the dots glide.${travel}`;
    case 'speed': {
      if (pane.match === null) return '';
      const name = flow ? 'Flow matching' : 'Diffusion';
      if (pane.match >= 0.75) return `${name} still draws it well: <b>${match} match</b>.`;
      if (pane.match >= 0.5) return `${name} starts to blur the shape: <b>${match} match</b>.`;
      return `${name} loses the shape: <b>${match} match</b>. ${flow ? 'Even it needs a few steps.' : 'It runs out of steps while its dots are still noisy.'}`;
    }
    case 'guide': {
      if (!pane.scored || !twoClasses()) return '';
      const { on, guidance, mix } = pane.scored, own = percent(on[mix]);
      switch (beat(guidance)) {
        case 'nothing': return `Told nothing, it puts <b>${percent(on[0])}</b> of its dots on ${inked('A')} and <b>${percent(on[1])}</b> on ${inked('B')}.`;
        case 'told': return guidance === 1 ? `Told to draw ${inked('AB'[mix])}, it puts <b>${own}</b> of its dots there.`
          : `Pushed only part of the way, it puts <b>${own}</b> of its dots on ${inked('AB'[mix])}.`;
        case 'pushed': {
          const before = pane.plainMatch[mix], drops = before !== null && pane.match !== null && pane.match < before - 0.02;
          return `It puts <b>${own}</b> of its dots on ${inked('AB'[mix])}${drops ? `, but they cover it less well: the match drops from ${percent(before)} to <b>${match}</b>` : match && `, with a match of ${match}`}.`;
        }
      }
    }
    case 'explore': return '';
  }
}

/** The one thing to remember from this chapter. */
export function takeaway(flow: Pane, diffusion: Pane, speed: string): string {
  switch (state.chapter) {
    case 'draw': return 'Watch for two things: which model learns sooner, and which one draws faster.';
    case 'teach': return 'Flow matching learns to retrace straight lines. Diffusion learns to undo the random noise added at each timestep.';
    case 'train': {
      if (!finished()) return '';
      const a = flow.passedAt, b = diffusion.passedAt;
      if (!a || !b) return a ? 'Flow matching learned to draw it well. Diffusion did not quite get there.'
        : b ? 'Diffusion learned to draw it well. Flow matching did not quite get there.' : '';
      const ratio = b / a;
      // one run is too noisy to quote a ratio, so give both counts and let the reader compare
      if (ratio > 1.15) return `Flow matching learned sooner: it could draw well after about ${about(a)} steps, diffusion after about ${about(b)}.`;
      if (ratio < 0.87) return `Diffusion learned sooner this time: it could draw well after about ${about(b)} steps, flow matching after about ${about(a)}.`;
      return 'Both models learned about equally fast this time.';
    }
    case 'generate': return state.diffusionSampler === 'ddpm'
      ? 'Both models finish the drawing, but flow matching takes a far shorter route.'
      : 'Without added noise, diffusion takes a short route too. Next, see whether it can hurry.';
    case 'speed': return speed;
    case 'guide': return !twoClasses() ? '' : {
      nothing: 'A model that is told nothing draws from everything it saw in training.',
      told: 'Conditioning chooses what to draw. The same model can draw either class, depending on what we tell it.',
      pushed: `Guidance trades variety for certainty: the dots keep to ${asked()}, but cover less of it.`,
    }[beat()];
    case 'explore': return '';
  }
}
