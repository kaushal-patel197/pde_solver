"""Autoregressive rollout of a one-step flow-map surrogate."""
from __future__ import annotations

import torch


@torch.no_grad()
def rollout(model: torch.nn.Module, y0: torch.Tensor, n_steps: int) -> torch.Tensor:
    """Roll the model forward n_steps times from y0.

    Parameters
    ----------
    model : nn.Module
        One-step flow map; model(y) -> y_next, y of shape (B, nx).
    y0 : (B, nx) tensor
        Initial state(s).
    n_steps : int
        Number of forward steps.

    Returns
    -------
    traj : (B, n_steps + 1, nx) tensor
        Rolled-out trajectory with traj[:, 0] = y0.
    """
    was_training = model.training
    model.eval()
    traj = [y0]
    y = y0
    for _ in range(n_steps):
        y = model(y)
        traj.append(y)
    if was_training:
        model.train()
    return torch.stack(traj, dim=1)
