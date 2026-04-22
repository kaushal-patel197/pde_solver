"""ResNet flow-map surrogate, following the poster's framing.

Architecture
------------
    y_{n+1} = y_n + project( ResBlock ∘ ... ∘ ResBlock ( embed(y_n) ) )

The outer residual connection implements the "identity + small perturbation"
structure that makes a ResNet a natural parameterization of a flow map for an
autonomous ODE system. The inner stack of residual blocks provides capacity
within a low-dimensional hidden space.

Parameter count with defaults (nx=128, hidden=40, n_blocks=4): ~24K.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Pre-activation-free residual MLP block in the hidden space.

    block(x) = x + W₂ · σ( W₁ · x )
    """

    def __init__(self, hidden: int, activation: type[nn.Module] = nn.Tanh):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.act = activation()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.act(self.fc1(x)))


class ResNetFML(nn.Module):
    def __init__(
        self,
        nx: int = 128,
        hidden: int = 40,
        n_blocks: int = 4,
        activation: type[nn.Module] = nn.Tanh,
    ):
        super().__init__()
        self.nx = nx
        self.hidden = hidden
        self.embed = nn.Linear(nx, hidden)
        self.blocks = nn.ModuleList(
            [ResBlock(hidden, activation=activation) for _ in range(n_blocks)]
        )
        self.project = nn.Linear(hidden, nx)
        self.act_embed = activation()

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        # y: (B, nx) -> next step prediction (B, nx)
        h = self.act_embed(self.embed(y))
        for block in self.blocks:
            h = block(h)
        delta = self.project(h)
        return y + delta

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
