# fml-bench

Benchmark for Flow-Map Learning (FML) surrogates on 1D reaction-diffusion PDEs.

**Status:** POC — Crank–Nicolson ground-truth solver + convergence test only.
Full phase 1/2/3 benchmark (ResNet-FML, OOD characterization, Pareto vs FNO/DeepONet)
is planned but not yet implemented.

## PDE

    ∂y/∂t = ν ∂²y/∂x² + λ(x) y + u(x,t),   x ∈ [0,1],   y(0,t) = y(1,t) = 0

## Quickstart

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e '.[dev]'
    pytest
    python -m fml_bench.solvers.cli_convergence   # writes results/cn_convergence.png

## Layout

- `src/fml_bench/solvers/crank_nicolson.py` — batched Thomas/solve_banded CN stepper
- `tests/test_cn_solver.py` — manufactured-solution convergence test (2nd order in h, Δt)
- `results/` — generated figures and metrics (gitignored except `.gitkeep`)

## References

- Churchill & Xiu (2023), arXiv:2307.11013 — original FML formulation
- Qin, Wu, Xiu (2018), arXiv:1811.05537 — RT-ResNet / RS-ResNet
- PDEBench — metric conventions
