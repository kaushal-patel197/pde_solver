# fml-bench

A benchmark for **Flow-Map Learning (FML)** surrogates on 1D reaction-diffusion PDEs.
Builds the empirical layer — ground-truth solver, training data, baselines, OOD
characterization — on top of a ResNet flow-map apparatus motivated by Churchill & Xiu
(2023).

**Status:** POC. The Crank–Nicolson ground-truth solver is implemented and shown to
converge at the expected 2nd order. The learning side (data generation, ResNet-FML,
baselines, OOD evaluation) is planned but not yet implemented.

## Problem

1D reaction-diffusion with Dirichlet boundaries:

$$\frac{\partial y}{\partial t} = \nu\,\frac{\partial^{2} y}{\partial x^{2}} + \lambda(x)\,y + u(x,t), \quad x \in [0,1], \quad y(0,t) = y(1,t) = 0$$

## Approach

Two-part stack:

1. **Ground truth.** A Crank–Nicolson finite-difference solver. CN is 2nd-order in
   both space and time and unconditionally stable, so the time step is a modelling
   choice rather than a CFL constraint. Per-timestep cost is a tridiagonal solve
   via `scipy.linalg.solve_banded`.

2. **Surrogate.** A ResNet-style flow map $\Phi_\theta$ approximating
   $y_{n+1} = \Phi(y_n)$, trained on $(y_n, y_{n+1})$ pairs from the CN solver.
   Residual blocks $y_{n+1} = y_n + F_\theta(y_n)$ are a natural parameterization:
   the structure mirrors an explicit ODE integrator and keeps the network close to
   the identity.

The surrogate is evaluated in **autoregressive rollout mode**
($\hat y_0 \to \hat y_1 \to \ldots \to \hat y_T$), not just one-step — rollout is
where the interesting failure modes live.

## What's in this repo today

| | |
|---|---|
| CN solver | [src/fml_bench/solvers/crank_nicolson.py](src/fml_bench/solvers/crank_nicolson.py) |
| Convergence test + unit tests (8 tests) | [tests/test_cn_solver.py](tests/test_cn_solver.py) |
| Convergence study CLI | [src/fml_bench/solvers/cli_convergence.py](src/fml_bench/solvers/cli_convergence.py) |

Measured log-log convergence slope of the CN solver on a manufactured solution:
**1.9997** across $h = 1/n$ for $n \in \{16, 32, 64, 128, 256, 512\}$. Pairwise
error ratios on refinement: `[3.997, 3.999, 3.9998, 4.0000, 4.0000]` — i.e. the
expected factor-of-4 reduction per halving of $h$ and $\Delta t$.

## Planned

- **Phase 1.** Training data generation (randomized $\lambda(x)$, $u(x,t)$, IC),
  ResNet-FML, training loop, rollout evaluation, K-step multi-step-loss ablation.
- **Phase 2.** Systematic OOD failure characterization across $\lambda$ shape, IC
  wavenumber, forcing regime, and rollout horizon. Metric panel: relative $L^2$,
  nRMSE, $L^\infty$, frequency-banded RMSE, divergence time, VRMSE.
- **Phase 3.** Compute-matched Pareto comparison against an FNO baseline
  (`neuraloperator`) and a DeepONet baseline (`deepxde`), with a skip-free MLP as
  an architectural ablation. Optional physics-informed variant with a PDE-residual
  regularizer.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'

pytest                                               # 8 tests, ~7s
python -m fml_bench.solvers.cli_convergence          # writes results/cn_convergence.{png,json}
```

## References

- Churchill, V. & Xiu, D. (2023). *Flow map learning for unknown dynamical systems:
  overview, implementation, and benchmarks.* [arXiv:2307.11013](https://arxiv.org/abs/2307.11013).
- Qin, T., Wu, K. & Xiu, D. (2018). *Data driven governing equations approximation
  using deep neural networks.* [arXiv:1811.05537](https://arxiv.org/abs/1811.05537).
- Li, Z. et al. (2020). *Fourier Neural Operator for parametric PDEs.*
  [arXiv:2010.08895](https://arxiv.org/abs/2010.08895).
- Lu, L., Jin, P. & Karniadakis, G. E. (2021). *DeepONet: learning nonlinear
  operators.* *Nat. Mach. Intell.* 3, 218–229.
- Takamoto, M. et al. (2022). *PDEBench: an extensive benchmark for scientific
  machine learning.* [arXiv:2210.07182](https://arxiv.org/abs/2210.07182). Metric
  conventions (rel-$L^2$, nRMSE, fRMSE) follow this paper.

## License

MIT — see [LICENSE](LICENSE).
