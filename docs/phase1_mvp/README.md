# Phase 1 MVP results

Snapshot of the first end-to-end run, committed so reviewers can see the
outputs without regenerating. All files in this folder are regenerable
from the code on `main` via:

```bash
python -m fml_bench.data.generate
python -m fml_bench.train --data data/phase1_mvp.npz --out results/phase1_mvp --epochs 500 --seed 0
python -m fml_bench.evaluate --data data/phase1_mvp.npz --run results/phase1_mvp
```

## Setup

| | |
|---|---|
| PDE | $\partial_t y = \nu\,\partial_{xx} y + \lambda(x)\,y$ (forcing $u \equiv 0$) |
| $\nu$ | 0.01 |
| $\lambda(x)$ | fixed 3-Gaussian mixture (see `data/generate.py::LAMBDA_COMPONENTS`) |
| Grid | $N_x = 128$, $N_t = 200$, $T = 5.0$, $\Delta t = 0.025$ |
| Ground truth | Crank–Nicolson (verified 2nd-order on the manufactured solution, slope 1.9997) |
| IC family | $y_0(x) = \sum_{k=1}^{5} (a_k/k)\,\sin(k\pi x)$, $a_k \sim \mathcal{N}(0, 1)$ |
| Trajectories | 500 total (400 train / 50 val / 50 test), seed 0 |
| Model | `ResNetFML(nx=128, hidden=40, n_blocks=4)`, 23,528 params, tanh |
| Loss | single-step MSE ($K = 1$) |
| Optimizer | AdamW, lr 3e-4 (cosine to 3e-6), weight decay 1e-5, grad clip 1.0 |
| Epochs | 500, batch 256, seed 0, CPU |
| Wall clock | 400 s (6 min 41 s) |

## Headline numbers (held-out test set, $N=50$)

| | value |
|---|---|
| **one-step rel-$L^2$** | **3.54e-5** |
| **rollout rel-$L^2$ at $T = 5.0$** | **1.04e+1** |

That is: the model predicts the next step to ~4 parts in $10^5$, but the
autoregressive rollout accumulates error exponentially and is dominated by
noise by mid-horizon.

## Error growth

| $t$ | rollout rel-$L^2$ |
|---|---|
| 0.00 | 0 (IC) |
| 0.12 | 7.5e-4 |
| 1.00 | 6.8e-3 |
| 2.00 | 6.5e-2 |
| 3.00 | 5.2e-1 |
| 4.00 | 3.6e+0 |
| 5.00 | 1.0e+1 |

Approximate doubling time ≈ 0.5 s. Error remains below 10 % through $t = 2$,
crosses 1 at $t \approx 3$, and is fully noise-dominated by $t = 5$.

## Artifacts

- [training_curves.png](training_curves.png) — train MSE and val rel-$L^2$ (one-step, rollout) vs epoch
- [rollout_gallery.png](rollout_gallery.png) — CN vs ResNet-FML on 4 held-out trajectories, 5 time snapshots
- [error_vs_t.png](error_vs_t.png) — log-scale rel-$L^2$ vs rollout horizon
- [metrics.json](metrics.json), [history.json](history.json), [train_meta.json](train_meta.json)

## What this connects to in the poster

- The poster describes the training loop and ResNet architecture but does not
  report a single number — this run supplies the empirical layer the poster
  left as future work. The apparatus is confirmed to train cleanly, so the
  poster's architecture choice is validated.
- The poster budgeted 100K trajectories × 50K epochs. This run used 500 × 500
  (roughly **$2 \times 10^{-4}$** of that compute) and the **one-step loss is
  already saturated at $\sim 10^{-5}$** — at this MVP scale the one-step
  bottleneck is not data or optimization, so pure scale-up is unlikely to
  close the rollout gap.
- What the poster listed as *future work* (rollout visualization and error
  analysis) is now the most informative plot in the run: error grows
  exponentially, motivating the K-step / pushforward-loss ablation flagged in
  the benchmark spec as the first Phase-1.5 experiment. This is the natural
  next step, and the result above is exactly the baseline it will be measured
  against.
