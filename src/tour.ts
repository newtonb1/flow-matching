// The words of the tour: what each chapter says, given where things stand.
import { isStale, state, type Chapter } from './state';
import { PASS_MARK, percent, type Pane } from './ui/pane';

export const CHAPTERS: { id: Chapter; name: string }[] = [
  { id: 'draw', name: 'Draw' },
  { id: 'teach', name: 'Teach' },
  { id: 'train', name: 'Train' },
  { id: 'generate', name: 'Generate' },
  { id: 'speed', name: 'Speed' },
  { id: 'explore', name: 'Explore' },
];

export const NEXT: Record<Chapter, string> = {
  draw: 'Next: how they learn',
  teach: 'Next: train them',
  train: 'Next: generate',
  generate: 'Next: use fewer steps',
  speed: 'Next: explore',
  explore: '',
};

export function story(): { headline: string; lead: string } {
  const { chapter, phase, steps } = state;
  switch (chapter) {
    case 'draw': return {
      headline: 'Choose something for them to learn',
      lead: 'Two models will each learn to turn random dots into this drawing. Pick an example, or paint your own in one or two colours.',
    };
    case 'teach': return {
      headline: 'Both learn from noisy examples, but answer different questions',
      lead: 'The drawing is mixed with random noise, and the model is asked about the result. Drag the slider to change the mix.',
    };
    case 'train': return phase === 'done' && !isStale() ? {
      headline: 'Both have learned the drawing',
      lead: 'Each loss settles near the lowest its question allows, the dashed line. The questions differ, so compare each loss with its own line, not with the other loss.',
    } : {
      headline: 'Train both at once',
      lead: 'Each trains for 6,000 steps. The dots show what it would generate at that moment.',
    };
    case 'generate': return {
      headline: 'Generate: from random dots to the drawing',
      lead: 'Both start from the same dots and take 50 steps. With that many, both get there. Watch how they travel.',
    };
    case 'speed': return {
      headline: 'Fewer steps means faster. Which one holds up?',
      lead: steps === 50 ? 'Every step runs the whole network once, so the time taken grows with the number of steps. Try fewer.'
        : `Every step runs the whole network once, so ${steps} steps are about ${+(50 / steps).toFixed(steps === 20 ? 1 : 0)}× faster than 50.`,
    };
    case 'explore': return {
      headline: 'Explore',
      lead: 'Every control is here, including guidance: how hard to push towards one colour. Hover over a model to see its prediction there.',
    };
  }
}

export function caption(pane: Pane): string {
  const flow = pane.method === 'flow', match = pane.match === null ? '' : percent(pane.match);
  switch (state.chapter) {
    case 'draw': return flow ? 'Starts from random dots.' : 'Starts from the same random dots.';
    case 'teach': return flow
      ? 'Drawing and noise are joined by a straight line. <b>Which way is the drawing, and how far?</b>'
      : 'Noise is blended in along a curve. <b>What noise was added?</b>';
    case 'train':
      if (!pane.step || isStale() && state.phase !== 'running') return 'Not trained on this drawing yet.';
      return pane.passedAt === null ? `Learning. ${match && `${match} match so far.`}`
        : `Reached a match of ${percent(PASS_MARK)} <b>around step ${(Math.round(pane.passedAt / 50) * 50).toLocaleString()}</b>${match && `, now ${match}`}.`;
    case 'generate': return flow ? '<b>Smooth paths.</b> Nothing is random after the start.'
      : state.diffusionSampler === 'ddpm' ? '<b>Jumpy paths.</b> A little fresh noise is added after every step.'
      : '<b>Smooth paths.</b> The same trained model, without the fresh noise.';
    case 'speed': return match && `<b>${match} match</b> with ${state.steps} steps.`;
    case 'explore': return '';
  }
}
