"""Evaluation metrics for flow-map surrogates.

All metrics operate on torch tensors and are differentiable where applicable,
but are typically called inside ``torch.no_grad()`` at evaluation time.

Shape conventions
-----------------
- pred, target are either (B, Nx)           (one-step predictions) or
                          (B, T, Nx)        (rolled trajectories).
"""
from __future__ import annotations

import torch


def relative_l2(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample relative L2 error ||pred - target||₂ / ||target||₂.

    Norm is computed over *all trailing dimensions*, i.e. shape (B, ...) is
    reduced to shape (B,). Caller averages or aggregates as needed. Matches
    the PDEBench / FNO convention.
    """
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: pred {pred.shape} vs target {target.shape}")
    flat_pred = pred.flatten(start_dim=1)
    flat_target = target.flatten(start_dim=1)
    num = torch.linalg.vector_norm(flat_pred - flat_target, dim=1)
    den = torch.linalg.vector_norm(flat_target, dim=1).clamp_min(eps)
    return num / den


def mean_relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean of per-sample relative L2 over the batch — scalar tensor."""
    return relative_l2(pred, target).mean()


def rollout_error_per_t(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Relative L2 error as a function of rollout time.

    Parameters
    ----------
    pred, target : (B, T, Nx) tensors
        Rolled-out and reference trajectories (must include t=0 frame).

    Returns
    -------
    err_t : (T,) tensor
        Mean per-sample relative L2 at each time index.
    """
    if pred.dim() != 3 or target.dim() != 3:
        raise ValueError(f"expected 3-D (B, T, Nx); got {pred.shape}, {target.shape}")
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    # Reshape to run relative_l2 per time step: per_t (T, B)
    T = pred.shape[1]
    errs = torch.empty(T, device=pred.device, dtype=pred.dtype)
    for t in range(T):
        errs[t] = mean_relative_l2(pred[:, t], target[:, t])
    return errs


def linf_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample max absolute error over all trailing dims -> (B,)."""
    flat = (pred - target).flatten(start_dim=1).abs()
    return flat.max(dim=1).values
