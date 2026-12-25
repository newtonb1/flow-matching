# Flow Matching Lab

Draw a shape and watch two generative methods learn it side by side: **flow matching** and **diffusion** (DDPM, or DDIM sampling of the same model). Both use the same small network, the same data and the same starting noise, so the differences you see come from the method.

Everything runs in the browser. There is no server and nothing to download at run time.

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
| `src/math/trainer.ts` | what each method learns. The two differ only in `batch()` |
| `src/math/sampler.ts` | how each method turns noise into a drawing, and guidance |
| `src/math/schedule.ts` | the noise schedule and the timing of sampling steps |
| `src/math/network.ts` | the network, its gradients and Adam |
| `assembly/index.ts` | the matrix arithmetic, compiled to WebAssembly |
| `src/worker.ts` | training and sampling off the page's thread |
| `src/ui/`, `src/main.ts` | drawing, charts and controls |

## Choices worth knowing

- **Sampling steps are bunched towards the end** for both methods. With even spacing, diffusion does much worse at low step counts, which would make the comparison unfair.
- **Training is paced to about 12 seconds**, slowly at first, because most of what there is to see happens in the first few hundred steps. Change `PACE_SECONDS` in `src/worker.ts`.
- **The two losses are not comparable.** One measures error in velocity, the other error in noise.
