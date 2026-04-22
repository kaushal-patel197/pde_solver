# Phase 1.5 — K-step loss ablation

The [Phase 1 MVP](../phase1_mvp/README.md) showed that the poster's single-step
MSE loss produces a one-step-accurate model that still **fails catastrophically
under autoregressive rollout** (one-step rel-$L^2$ $\sim 10^{-5}$,
rollout rel-$L^2$ at $T = 5$ $\approx 10$). This directory holds the first
ablation: K-step unrolled MSE loss for $K \in \{1, 3, 5\}$, same dataset,
same model, same seed.

## Result — K-step loss fixes the rollout failure on 1D RD

| $K$ | one-step rel-$L^2$ | rollout rel-$L^2$ at $t=2.5$ | rollout rel-$L^2$ at $T=5.0$ | wall clock | params |
|---|---|---|---|---|---|
| 1 | 3.54e-5 | 1.80e-1 | **1.04e+1** | 392 s | 23,528 |
| 3 | 3.13e-5 | 5.39e-3 | **2.51e-2** | 590 s | 23,528 |
| 5 | 3.91e-5 | 4.24e-3 | **9.85e-3** | 743 s | 23,528 |

- K=3 reduces rollout error at $T=5$ by **~415×** vs K=1.
- K=5 reduces it by **~1060×** (~2.5× further than K=3 — real gain, diminishing returns).
- One-step accuracy is effectively **unchanged** across K — the network is
  not trading per-step fidelity for rollout stability, it is simply learning
  a different fixed point of the optimisation.
- Compute overhead is modest: K=3 is ~1.5× K=1 wall-clock; K=5 is ~1.9×.

See [error_vs_t_overlay.png](error_vs_t_overlay.png) for the headline log-scale
curve and [rollout_gallery_overlay.png](rollout_gallery_overlay.png) for the
visual comparison on 3 held-out test trajectories at $t \in \{0, 1, 2.5, 4, 5\}$.

## How this connects to the poster

### The poster's choice

The poster adopts the Churchill–Xiu (2023) training recipe: **MSE on $(u_n, u_{n+1})$
pairs**, i.e. $K = 1$. This is the natural default when the flow map is treated
as an autonomous one-step operator, and the poster's "current implementation"
reports training at 100K trajectories × 50K epochs under this loss.

### What this ablation shows

The K=1 bottleneck is **not data-starvation or under-training**. At 500 trajectories
× 500 epochs the one-step loss is already fully saturated at $\sim 10^{-5}$;
the K=1 column above would not meaningfully improve with 200× more compute.
The surrogate is one-step-accurate but rollout-unstable because it has never
been trained on its own (off-manifold) outputs.

K>1 fixes that at negligible extra cost — ~1.5–2× wall-clock for 400×–1000×
rollout-error reduction. On this PDE the K-step loss is the right knob; epochs
and trajectories were not.

### Contrast with the prior literature

K-step / multi-step losses predate Churchill & Xiu's 2023 flow-map framing —
Qin, Wu & Xiu (2018, arXiv:1811.05537) proposed the same structure as
*RT-ResNet / RS-ResNet* in the learning-dynamical-systems line. So the
ablation is not novel methodology; what is novel is the **evidence on 1D RD**.

Lippe et al. (PDE-Refiner, arXiv:2308.05732) reported that the related
*pushforward trick* (Brandstetter et al. 2022) does **not** help on
Kuramoto–Sivashinsky, a much stiffer problem with chaotic dynamics. A reader
might reasonably have expected a similar negative result here. On 1D RD
(smooth, linear-in-state, diffusion-dominated) we see a **strong positive**
effect — K-step training fixes the rollout failure cleanly. The discrepancy
with Lippe et al. is itself a defensible finding: whether unrolled-loss
training helps appears to depend on the structure of the underlying
dynamics, and 1D RD is firmly in the regime where it does.

## Reproduce

```bash
# (from the repo root, venv active, deps installed via .[dev,learn])
python -m fml_bench.data.generate
bash scripts/run_kstep_ablation.sh                # runs K=1, K=3, K=5 (~30 min CPU)
python -m fml_bench.compare_kstep \
    --data data/phase1_mvp.npz \
    --runs results/phase1_kstep/K1 results/phase1_kstep/K3 results/phase1_kstep/K5 \
    --out  results/phase1_kstep/comparison
```

## Files

| | |
|---|---|
| [error_vs_t_overlay.png](error_vs_t_overlay.png) | log-scale rollout rel-$L^2$ vs $t$, one curve per $K$ (headline figure) |
| [rollout_gallery_overlay.png](rollout_gallery_overlay.png) | CN ground truth vs ResNet-FML at each $K$, 3 trajectories × 5 snapshots |
| [summary.md](summary.md), [summary.json](summary.json) | headline metrics table |
| `train_meta_K{1,3,5}.json` | per-run training metadata (wall clock, seeds, hyperparameters) |
