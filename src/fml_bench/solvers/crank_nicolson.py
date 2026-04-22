"""Crank–Nicolson solver for 1D reaction-diffusion.

PDE:  ∂y/∂t = ν ∂²y/∂x² + λ(x) y + u(x,t),  x ∈ [0,1],  Dirichlet y(0,t)=y(1,t)=0.

Discretization
--------------
Uniform spatial grid with ``nx_cells`` subintervals and Dirichlet endpoints.
Work on the interior grid of ``N = nx_cells - 1`` points with spacing
``h = 1/nx_cells``. Since boundary values are zero, they contribute nothing
to the finite-difference stencils and can be omitted from the linear system.

Operator ``L = ν D₂ + diag(λ)`` is tridiagonal. CN step is

    (I - Δt/2 · L) y^{n+1} = (I + Δt/2 · L) y^n + Δt/2 (u^n + u^{n+1})

Both sides are tridiagonal; we solve with ``scipy.linalg.solve_banded``.
"""
from __future__ import annotations

from typing import Callable, Union

import numpy as np
from scipy.linalg import solve_banded

Forcing = Union[np.ndarray, Callable[[float], np.ndarray], None]


def second_derivative_banded(n: int, h: float) -> np.ndarray:
    """Build the (3, n) banded-form 2nd-derivative operator on n interior points.

    Stencil (1/h²)·[1, -2, 1] with Dirichlet zero BCs. Banded storage layout
    expected by ``scipy.linalg.solve_banded`` with ``(l, u) = (1, 1)``:

        row 0  super-diagonal  (entry [0, 0] is unused, shifted-up convention)
        row 1  main diagonal
        row 2  sub-diagonal    (entry [2, -1] is unused)
    """
    inv_h2 = 1.0 / (h * h)
    band = np.zeros((3, n))
    band[0, 1:] = inv_h2
    band[1, :] = -2.0 * inv_h2
    band[2, :-1] = inv_h2
    return band


def _apply_banded(band: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Apply a (3, n) banded tridiagonal operator to vector v of shape (n,).

    Kept simple and single-vector on purpose — batch is handled by looping
    in ``solve_rd_batch``. Inlining this as a closed-form matvec avoids an
    allocation of the dense tridiagonal for each timestep.
    """
    out = band[1, :] * v
    out[:-1] += band[0, 1:] * v[1:]
    out[1:] += band[2, :-1] * v[:-1]
    return out


def _resolve_forcing(
    forcing: Forcing, nt: int, n: int, dt: float
) -> Callable[[int], np.ndarray]:
    """Normalize the ``forcing`` argument into an index -> (n,) callable."""
    if forcing is None:
        zeros = np.zeros(n)
        return lambda _idx: zeros
    if isinstance(forcing, np.ndarray):
        if forcing.shape != (nt + 1, n):
            raise ValueError(
                f"forcing array shape {forcing.shape} != expected ({nt + 1}, {n})"
            )
        return lambda idx: forcing[idx]
    if callable(forcing):
        return lambda idx: np.asarray(forcing(idx * dt), dtype=float)
    raise TypeError(f"unsupported forcing type: {type(forcing)!r}")


def solve_rd(
    y0: np.ndarray,
    nu: float,
    lam: np.ndarray,
    dt: float,
    nt: int,
    h: float,
    forcing: Forcing = None,
) -> np.ndarray:
    """Solve the 1D RD PDE on the interior grid with Crank–Nicolson.

    Parameters
    ----------
    y0 : (n,) float array
        Initial state on the interior grid (boundary zeros are implicit).
    nu : float
        Diffusion coefficient, ν > 0.
    lam : (n,) float array
        Reaction coefficient λ(x_i) at each interior node.
    dt : float
        Time step.
    nt : int
        Number of CN steps to take. Output has ``nt + 1`` time snapshots.
    h : float
        Spatial step (uniform).
    forcing : ndarray of shape (nt+1, n), callable t -> (n,), or None
        External forcing u(x, t). If callable it is sampled at ``t = k*dt``.

    Returns
    -------
    (nt + 1, n) float array
        Trajectory on the interior grid, ``traj[0] = y0``.
    """
    y0 = np.asarray(y0, dtype=float)
    lam = np.asarray(lam, dtype=float)
    n = y0.shape[0]
    if lam.shape != (n,):
        raise ValueError(f"lam shape {lam.shape} != expected ({n},)")

    d2 = second_derivative_banded(n, h)
    # L = ν D₂ + diag(λ)  (tridiagonal; λ lives on the main diagonal)
    L = nu * d2
    L[1, :] += lam

    # A = I - dt/2 · L  (LHS),  B = I + dt/2 · L  (applied to y^n on RHS)
    A = -0.5 * dt * L
    A[1, :] += 1.0
    B = 0.5 * dt * L
    B[1, :] += 1.0

    get_u = _resolve_forcing(forcing, nt, n, dt)

    traj = np.empty((nt + 1, n), dtype=float)
    traj[0] = y0
    y = y0.copy()
    u_n = get_u(0)
    for k in range(nt):
        u_np1 = get_u(k + 1)
        rhs = _apply_banded(B, y) + 0.5 * dt * (u_n + u_np1)
        y = solve_banded((1, 1), A, rhs)
        traj[k + 1] = y
        u_n = u_np1
    return traj


def solve_rd_with_boundary(
    y0_full: np.ndarray,
    nu: float,
    lam_full: np.ndarray,
    dt: float,
    nt: int,
    forcing_full: Forcing = None,
) -> np.ndarray:
    """Convenience wrapper that takes full-grid inputs (including endpoints).

    ``y0_full`` is length ``nx = n_interior + 2``. Endpoints are assumed zero
    and preserved in the output. ``h = 1 / (nx - 1)``.
    """
    y0_full = np.asarray(y0_full, dtype=float)
    lam_full = np.asarray(lam_full, dtype=float)
    nx = y0_full.shape[0]
    h = 1.0 / (nx - 1)

    if forcing_full is None:
        forcing_interior: Forcing = None
    elif isinstance(forcing_full, np.ndarray):
        forcing_interior = forcing_full[:, 1:-1]
    else:
        def forcing_interior(t: float) -> np.ndarray:  # type: ignore[misc]
            return np.asarray(forcing_full(t), dtype=float)[1:-1]

    traj_interior = solve_rd(
        y0_full[1:-1], nu, lam_full[1:-1], dt, nt, h, forcing_interior
    )
    traj_full = np.zeros((nt + 1, nx), dtype=float)
    traj_full[:, 1:-1] = traj_interior
    return traj_full
