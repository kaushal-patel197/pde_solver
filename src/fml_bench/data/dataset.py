"""PyTorch Datasets on top of the Phase-1 .npz file."""
from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset


class Phase1Bundle(NamedTuple):
    trajectories: np.ndarray  # (N, Nt+1, Nx) float32
    x: np.ndarray             # (Nx,) float32
    lambda_x: np.ndarray      # (Nx,) float32
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def load_phase1(path: Path | str) -> Phase1Bundle:
    npz = np.load(path)
    return Phase1Bundle(
        trajectories=npz["trajectories"],
        x=npz["x"],
        lambda_x=npz["lambda_x"],
        train_idx=npz["train_idx"],
        val_idx=npz["val_idx"],
        test_idx=npz["test_idx"],
    )


class FlowMapPairDataset(Dataset):
    """Yields (y_n, y_{n+1}) pairs from a set of trajectories.

    Given trajectories of shape (N, Nt+1, Nx), exposes N * Nt pairs indexed
    as (trajectory_index * Nt) + step_index.

    Returns tensors of shape (Nx,) each. A DataLoader batches them into (B, Nx).
    """

    def __init__(self, trajectories: np.ndarray):
        if trajectories.ndim != 3:
            raise ValueError(f"expected 3-D trajectories, got shape {trajectories.shape}")
        self._traj = torch.from_numpy(np.ascontiguousarray(trajectories))
        self._n_traj, self._n_snap, self._nx = self._traj.shape
        self._pairs_per_traj = self._n_snap - 1

    def __len__(self) -> int:
        return self._n_traj * self._pairs_per_traj

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        traj_i, step = divmod(idx, self._pairs_per_traj)
        return self._traj[traj_i, step], self._traj[traj_i, step + 1]

    @property
    def trajectories(self) -> torch.Tensor:
        """Underlying trajectory tensor (N, Nt+1, Nx), no copy."""
        return self._traj
