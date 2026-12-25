# Flow Matching Lab

An interactive comparison of two generative modelling methods, **flow matching** and **diffusion** (DDPM, with DDPM or DDIM sampling), on a two-dimensional distribution. Both methods use the same network architecture, the same training data and the same starting noise, so differences in the results come from the method.

The demonstration has seven chapters:

1. **Data**: select or paint a distribution with one or two classes.
2. **Objective**: how each method combines data and Gaussian noise, and what each network is trained to predict (a velocity for flow matching, the noise for diffusion).
3. **Training**: train both networks and compare the overlap between samples and data after the same number of training steps.
4. **Inference**: transform Gaussian noise into samples, with deterministic Euler steps for flow matching and stochastic steps for DDPM.
5. **Steps**: compare the overlap for 50 down to 4 sampling steps.
6. **Conditioning**: compare unconditional samples, samples conditioned on a class label, and samples with classifier-free guidance.
7. **Explore**: change every setting.

Move between chapters with the buttons or the arrow keys. All training and sampling runs in the browser, without a server.

## Run it

Needs Node 20.19 or newer.

```sh
npm install
npm run dev      # local copy, updates as you edit
npm test         # checks the math, and trains both methods for real
npm run build    # production build in dist/
```

## Publish it

Push to GitHub, then set **Settings → Pages → Source** to **GitHub Actions**. Every push to `main` is tested, built and published by `.github/workflows/deploy.yml`.

## Where things are

| | |
|---|---|
| `src/math/trainer.ts` | training. The two methods differ only in `batch()` |
| `src/math/sampler.ts` | inference for each method, and classifier-free guidance |
| `src/math/schedule.ts` | the noise schedule and the timing of sampling steps |
| `src/math/network.ts` | the network, its gradients and Adam |
| `assembly/index.ts` | the matrix arithmetic, compiled to WebAssembly |
| `src/math/floor.ts` | the irreducible error of each objective |
| `src/tour.ts` | the text of each chapter |
| `src/worker.ts` | training and sampling off the page's thread |
| `src/ui/`, `src/main.ts` | drawing, charts and controls |

## Choices worth knowing

- **Sampling steps are bunched towards the end** for both methods. With even spacing, diffusion does much worse at low step counts, which would make the comparison unfair.
- **Training is paced to about 12 seconds**, slowly at first, because most of what there is to see happens in the first few hundred steps. Change `PACE_SECONDS` in `src/worker.ts`.
- **The two losses are not comparable.** One measures error in velocity, the other error in noise. The dashed line on each chart is the irreducible error.
- **This is a small 2D example, not a benchmark.** Much of the gap at low step counts comes from the noise schedule and the sampler, and more advanced diffusion samplers narrow it.
