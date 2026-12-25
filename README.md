# Flow Matching Lab

Draw a shape and watch two generative methods learn it side by side: **flow matching** and **diffusion** (DDPM, or DDIM sampling of the same model). Both use the same small network, the same data and the same starting noise, so the differences you see come from the method.

It is laid out as a short tour, one idea per screen:

1. **Draw** something to learn.
2. **Teach**: watch the drawing fall apart, along straight lines for flow matching, and through random noise added at each timestep for diffusion. Each model learns to undo its own version.
3. **Train** both at once and see which one learns to draw sooner.
4. **Generate**: watch the dots head almost straight for the drawing, or stagger there.
5. **Speed**: cut the number of steps and see which model can still draw.
6. **Guide**: tell the models nothing, then which class to draw, then push harder than that, and see what conditioning and guidance each do.
7. **Explore**: every control.

Move with the buttons or the arrow keys. Everything runs in the browser. There is no server and nothing to download at run time.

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
| `src/math/floor.ts` | the lowest loss each method could reach on a drawing |
| `src/tour.ts` | the words of the tour |
| `src/worker.ts` | training and sampling off the page's thread |
| `src/ui/`, `src/main.ts` | drawing, charts and controls |

## Choices worth knowing

- **Sampling steps are bunched towards the end** for both methods. With even spacing, diffusion does much worse at low step counts, which would make the comparison unfair.
- **Training is paced to about 12 seconds**, slowly at first, because most of what there is to see happens in the first few hundred steps. Change `PACE_SECONDS` in `src/worker.ts`.
- **The two losses are not comparable.** One measures error in velocity, the other error in noise. The dashed line on each chart is its own lowest possible value.
- **This is a small 2D example, not a benchmark.** Much of the gap at low step counts comes from the noise schedule and the sampler, and more advanced diffusion samplers narrow it.
