// Gives every test file the same random numbers on each run, so that a failure means the code changed.
// The limits in the tests should hold for any seed. To try another: SEED=2 npm test
let state = Number(process.env.SEED ?? 1) * 0x9e3779b1 | 0;

/** mulberry32 */
Math.random = () => {
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
