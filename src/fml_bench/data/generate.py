"""Phase-1 MVP dataset generation.

Autonomous-flow-map setup matching the poster's framing:
    * ν, λ(x) are **fixed across trajectories**
    * forcing u(x, t) ≡ 0
    * initial condition y₀ varies between trajectories (sum of Fourier modes)

Rationale — the Churchill-Xiu-style flow map Φ is only well-defined for an
autonomous system. Randomizing λ or u across trajectories turns the surrogate
into an expectation over a distribution, which makes per-trajectory CN
comparison ill-posed. Fixed λ + zero u keeps Phase 1 a faithful reproduction
of the poster's setup. Distribution shift in λ / u is the subject of Phase 2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fml_bench.solvers.crank_nicolson import solve_rd_with_boundary


# ---------------------------------------------------------------------------
# Fixed problem specification (Phase-1 MVP)
# ---------------------------------------------------------------------------
NU: float = 0.01
NX: int = 128          # total grid points including endpoints
NT: int = 200          # time steps (→ Nt+1 = 201 snapshots)
T_FINAL: float = 5.0

# Lambda(x): fixed 3-Gaussian mixture. Hard-coded so the ground-truth PDE is
# bit-identical across runs, independent of library RNG behaviour.
LAMBDA_COMPONENTS: tuple[tuple[float, float, float], ...] = (
    # (center, width, amplitude)
    (0.25, 0.10, -1.5),
    (0.55, 0.08, +1.0),
    (0.80, 0.12, -0.8),
)

# Initial-condition distribution: y₀(x) = Σ_{k=1..KMAX} a_k/k · sin(kπx),
# a_k ~ N(0, 1).  1/k weighting gives a physical decaying Fourier spectrum;
# sin(kπx) is identically zero at x ∈ {0, 1} so Dirichlet BCs are honoured.
IC_KMAX: int = 5


@dataclass(frozen=True)
class DatasetSpec:
    n_traj: int = 500
    n_train: int = 400
    n_val: int = 50
    n_test: int = 50
    seed: int = 0

    def __post_init__(self) -> None:
        tot = self.n_train + self.n_val + self.n_test
        if tot != self.n_traj:
            raise ValueError(
                f"n_traj ({self.n_traj}) != n_train+n_val+n_test ({tot})"
            )


def lambda_profile(x: np.ndarray) -> np.ndarray:
    """Evaluate the fixed λ(x) on the full grid."""
    out = np.zeros_like(x)
    for c, w, a in LAMBDA_COMPONENTS:
        out += a * np.exp(-((x - c) / w) ** 2)
    return out


def sample_initial_conditions(n: int, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample n IC's on the given full grid. Shape (n, nx)."""
    nx = x.shape[0]
    a = rng.standard_normal(size=(n, IC_KMAX))
    # 1/k spectral weighting
    weights = 1.0 / np.arange(1, IC_KMAX + 1)
    a = a * weights  # broadcasts over last axis
    # Basis: sin(k π x) for k = 1..KMAX — zero at the Dirichlet boundaries.
    k = np.arange(1, IC_KMAX + 1)
    basis = np.sin(np.pi * np.outer(k, x))  # (KMAX, nx)
    return a @ basis  # (n, nx)


def generate(spec: DatasetSpec, out_path: Path) -> dict:
    """Generate all trajectories, save to a single .npz file, return metadata."""
    rng = np.random.default_rng(spec.seed)
    x = np.linspace(0.0, 1.0, NX)
    lam = lambda_profile(x)
    dt = T_FINAL / NT

    y0s = sample_initial_conditions(spec.n_traj, x, rng)

    # Run CN for each trajectory. Phase-1 MVP has no forcing, so pass None.
    trajs = np.empty((spec.n_traj, NT + 1, NX), dtype=np.float64)
    for i, y0 in enumerate(y0s):
        trajs[i] = solve_rd_with_boundary(y0, nu=NU, lam_full=lam, dt=dt, nt=NT)

    # Deterministic contiguous split: first n_train, then n_val, then n_test.
    # No shuffle here because y0s are already independently drawn from the RNG.
    splits = {
        "train": slice(0, spec.n_train),
        "val": slice(spec.n_train, spec.n_train + spec.n_val),
        "test": slice(spec.n_train + spec.n_val, spec.n_traj),
    }

    # Save as float32 for training efficiency; note fp64→fp32 cast error is ~1e-7.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        trajectories=trajs.astype(np.float32),
        x=x.astype(np.float32),
        lambda_x=lam.astype(np.float32),
        train_idx=np.arange(splits["train"].start, splits["train"].stop),
        val_idx=np.arange(splits["val"].start, splits["val"].stop),
        test_idx=np.arange(splits["test"].start, splits["test"].stop),
    )

    meta = {
        "schema_version": 1,
        "problem": {
            "pde": "dy/dt = nu * d2y/dx2 + lambda(x) * y",
            "nu": NU,
            "nx": NX,
            "nt": NT,
            "T": T_FINAL,
            "dt": dt,
            "lambda_components": LAMBDA_COMPONENTS,
            "ic_kmax": IC_KMAX,
            "ic_family": "sum_{k=1..KMAX} (N(0,1)/k) * sin(k pi x)",
            "boundary": "Dirichlet y(0,t) = y(1,t) = 0",
            "forcing": "zero",
        },
        "n_traj": spec.n_traj,
        "n_train": spec.n_train,
        "n_val": spec.n_val,
        "n_test": spec.n_test,
        "seed": spec.seed,
        "dtype_on_disk": "float32",
        "ground_truth_dtype": "float64",
        "path": str(out_path),
    }
    (out_path.parent / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def main() -> None:
    spec = DatasetSpec()
    repo_root = Path(__file__).resolve().parents[3]
    out = repo_root / "data" / "phase1_mvp.npz"
    meta = generate(spec, out)
    print(f"Wrote {out}  ({meta['n_traj']} trajectories, "
          f"{meta['n_traj'] * (meta['problem']['nt'] + 1) * meta['problem']['nx'] * 4 / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
