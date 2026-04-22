"""Convergence and smoke tests for the Crank–Nicolson solver.

Primary test: a manufactured solution with known analytic form is used to
verify that the solver converges at 2nd order in both h and Δt, as expected
for Crank–Nicolson with a standard 3-point Laplacian stencil.
"""
from __future__ import annotations

import numpy as np
import pytest

from fml_bench.solvers.crank_nicolson import (
    second_derivative_banded,
    solve_rd,
    solve_rd_with_boundary,
)


# ---------------------------------------------------------------------------
# Manufactured solution: y(x, t) = sin(π x) · exp(-π² ν t)
#
# Satisfies ∂y/∂t = ν ∂²y/∂x² + λ y + u with λ ≡ 0 and u ≡ 0, because
#     ∂y/∂t    = -π² ν · sin(πx) · e^{-π² ν t} = -π² ν · y
#     ∂²y/∂x² = -π² · sin(πx) · e^{-π² ν t}    = -π² · y
# so the RHS is ν · (-π² y) = -π² ν y, matching.
# ---------------------------------------------------------------------------
NU = 0.01


def exact(x: np.ndarray, t: float) -> np.ndarray:
    return np.sin(np.pi * x) * np.exp(-np.pi * np.pi * NU * t)


def _run_manufactured(nx_cells: int, nt: int, T: float = 1.0) -> float:
    """Run the solver on the manufactured IVP and return L2 error at t=T."""
    nx = nx_cells + 1  # total points including both Dirichlet endpoints
    x = np.linspace(0.0, 1.0, nx)
    y0 = exact(x, 0.0)
    lam = np.zeros(nx)
    dt = T / nt

    traj = solve_rd_with_boundary(y0, nu=NU, lam_full=lam, dt=dt, nt=nt)
    y_num = traj[-1]
    y_ref = exact(x, T)
    h = 1.0 / nx_cells
    # Discrete L2 norm with trapezoidal weight (endpoints carry half weight).
    diff = y_num - y_ref
    weights = np.full(nx, h)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return float(np.sqrt(np.sum(weights * diff * diff)))


# ---------------------------------------------------------------------------


def test_second_derivative_banded_layout():
    band = second_derivative_banded(5, h=0.25)
    # Super-diagonal occupies row 0, positions 1..N-1
    assert np.allclose(band[0, 1:], 1.0 / 0.25**2)
    assert band[0, 0] == 0.0
    # Main diagonal -2/h²
    assert np.allclose(band[1, :], -2.0 / 0.25**2)
    # Sub-diagonal row 2, positions 0..N-2
    assert np.allclose(band[2, :-1], 1.0 / 0.25**2)
    assert band[2, -1] == 0.0


def test_cn_preserves_zero_state():
    """Zero initial state + zero forcing + zero reaction ⇒ stays zero."""
    n = 32
    h = 1.0 / (n + 1)
    y0 = np.zeros(n)
    lam = np.zeros(n)
    traj = solve_rd(y0, nu=0.01, lam=lam, dt=0.01, nt=50, h=h)
    assert np.allclose(traj, 0.0)


def test_cn_decay_sign():
    """Pure diffusion must decrease the L2 norm of a non-zero interior state."""
    n = 64
    h = 1.0 / (n + 1)
    x_int = np.arange(1, n + 1) * h
    y0 = np.sin(np.pi * x_int)
    lam = np.zeros(n)
    traj = solve_rd(y0, nu=0.05, lam=lam, dt=0.01, nt=100, h=h)
    norms = np.linalg.norm(traj, axis=1)
    # Strictly decreasing
    assert np.all(np.diff(norms) < 0)


def test_cn_boundaries_stay_zero():
    """Dirichlet boundary values in the full-grid wrapper must remain zero."""
    nx = 33
    x = np.linspace(0.0, 1.0, nx)
    y0 = np.sin(np.pi * x)  # matches BCs: sin(0)=sin(π)=0
    lam = np.zeros(nx)
    traj = solve_rd_with_boundary(y0, nu=0.01, lam_full=lam, dt=0.01, nt=20)
    assert np.all(traj[:, 0] == 0.0)
    assert np.all(traj[:, -1] == 0.0)


def test_cn_forcing_array_shape_check():
    """Wrong forcing shape raises ValueError."""
    n = 16
    h = 1.0 / (n + 1)
    y0 = np.zeros(n)
    lam = np.zeros(n)
    bad = np.zeros((5, n))  # should be (nt+1, n) = (11, n)
    with pytest.raises(ValueError):
        solve_rd(y0, nu=0.01, lam=lam, dt=0.01, nt=10, h=h, forcing=bad)


def test_cn_callable_forcing_matches_array_forcing():
    """Passing forcing as a callable vs as an array should give identical results."""
    n = 16
    h = 1.0 / (n + 1)
    x_int = np.arange(1, n + 1) * h
    y0 = np.sin(np.pi * x_int)
    lam = 0.5 * np.ones(n)
    dt, nt = 0.01, 20

    def u_fn(t: float) -> np.ndarray:
        return np.sin(np.pi * x_int) * np.cos(3.0 * t)

    u_arr = np.stack([u_fn(k * dt) for k in range(nt + 1)])
    traj_fn = solve_rd(y0, 0.01, lam, dt, nt, h, forcing=u_fn)
    traj_arr = solve_rd(y0, 0.01, lam, dt, nt, h, forcing=u_arr)
    assert np.allclose(traj_fn, traj_arr, rtol=0, atol=1e-14)


def test_cn_manufactured_low_error_at_spec_resolution():
    """At Nx=128, Nt=200, T=5.0 (the spec resolution), absolute error must be <1e-4."""
    err = _run_manufactured(nx_cells=127, nt=200, T=5.0)
    assert err < 1e-4, f"manufactured solution error {err:.3e} exceeds 1e-4 at spec res"


def test_cn_second_order_convergence():
    """Halving h and Δt together must give slope ≈ 2 on log-log error vs h.

    We run the manufactured problem at three resolutions (nx_cells, nt):
    (32, 20), (64, 40), (128, 80), T = 1.0.  The least-squares slope of
    log(error) vs log(h) must be between 1.85 and 2.15.  This is looser
    than a strict 2.0 to tolerate finite-precision at the finest grid.
    """
    T = 1.0
    configs = [(32, 20), (64, 40), (128, 80), (256, 160)]
    hs, errs = [], []
    for nx_cells, nt in configs:
        err = _run_manufactured(nx_cells, nt, T=T)
        hs.append(1.0 / nx_cells)
        errs.append(err)
    hs = np.array(hs)
    errs = np.array(errs)
    # Least-squares fit log(err) = p · log(h) + c
    slope, _ = np.polyfit(np.log(hs), np.log(errs), 1)
    # Also pairwise ratios should approach 4
    ratios = errs[:-1] / errs[1:]
    assert 1.85 <= slope <= 2.15, (
        f"convergence slope {slope:.3f} outside [1.85, 2.15]; "
        f"errs={errs.tolist()}, ratios={ratios.tolist()}"
    )
    # All pairwise ratios should be ≥ 3.5 (a bit of slack around the ideal 4)
    assert np.all(ratios >= 3.5), f"error-ratio sequence {ratios} too small"
