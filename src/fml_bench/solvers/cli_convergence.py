"""Convergence study + plot for the CN solver.

Runs the manufactured-solution problem at a sweep of resolutions,
fits a log-log slope, and writes ``results/cn_convergence.png`` plus
``results/cn_convergence.json`` with the raw numbers.

Usage
-----
    python -m fml_bench.solvers.cli_convergence
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fml_bench.solvers.crank_nicolson import solve_rd_with_boundary

NU = 0.01
T = 1.0


def exact(x: np.ndarray, t: float) -> np.ndarray:
    return np.sin(np.pi * x) * np.exp(-np.pi * np.pi * NU * t)


def l2_error(nx_cells: int, nt: int) -> float:
    nx = nx_cells + 1
    x = np.linspace(0.0, 1.0, nx)
    y0 = exact(x, 0.0)
    lam = np.zeros(nx)
    dt = T / nt
    traj = solve_rd_with_boundary(y0, nu=NU, lam_full=lam, dt=dt, nt=nt)
    diff = traj[-1] - exact(x, T)
    h = 1.0 / nx_cells
    w = np.full(nx, h)
    w[0] *= 0.5
    w[-1] *= 0.5
    return float(np.sqrt(np.sum(w * diff * diff)))


def main() -> None:
    configs = [(16, 10), (32, 20), (64, 40), (128, 80), (256, 160), (512, 320)]
    hs, dts, errs = [], [], []
    for nx_cells, nt in configs:
        err = l2_error(nx_cells, nt)
        hs.append(1.0 / nx_cells)
        dts.append(T / nt)
        errs.append(err)

    hs_a = np.array(hs)
    errs_a = np.array(errs)
    slope, intercept = np.polyfit(np.log(hs_a), np.log(errs_a), 1)

    ref2 = np.exp(intercept) * hs_a**2  # pure slope-2 line anchored at fit intercept

    results_dir = Path(__file__).resolve().parents[3] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=120)
    ax.loglog(hs_a, errs_a, "o-", label=f"CN (measured slope = {slope:.2f})")
    ax.loglog(hs_a, ref2, "k--", alpha=0.5, label=r"slope-2 reference")
    ax.set_xlabel("h (spatial step)")
    ax.set_ylabel(r"$\|y_{\mathrm{num}} - y_{\mathrm{exact}}\|_{L^2}$ at $t = T$")
    ax.set_title(
        "Crank–Nicolson convergence on 1D RD\n"
        rf"manufactured solution $y=\sin(\pi x)e^{{-\pi^2\nu t}}$, $\nu={NU}$, $T={T}$"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "cn_convergence.png")
    plt.close(fig)

    payload = {
        "nu": NU,
        "T": T,
        "manufactured_solution": "sin(pi x) * exp(-pi^2 nu t)",
        "configs": [{"nx_cells": a, "nt": b} for a, b in configs],
        "h": hs,
        "dt": dts,
        "l2_error": errs,
        "log_log_slope": slope,
        "pairwise_error_ratios": [errs[i] / errs[i + 1] for i in range(len(errs) - 1)],
    }
    out_json = results_dir / "cn_convergence.json"
    out_json.write_text(json.dumps(payload, indent=2))

    print(f"Wrote {results_dir / 'cn_convergence.png'}")
    print(f"Wrote {out_json}")
    print(f"Fitted slope: {slope:.4f}  (expect ~2.0)")
    print("Pairwise error ratios:", payload["pairwise_error_ratios"])


if __name__ == "__main__":
    main()
