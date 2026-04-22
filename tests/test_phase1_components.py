"""Smoke + correctness tests for the Phase-1 learning stack."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fml_bench.data.dataset import FlowMapKStepDataset, FlowMapPairDataset
from fml_bench.metrics import mean_relative_l2, rollout_error_per_t, relative_l2
from fml_bench.models.resnet_fml import ResNetFML
from fml_bench.rollout import rollout
from fml_bench.train import kstep_forward


def test_resnet_forward_shape_and_identity_bias():
    """At init with Tanh the network should be close to the identity map.

    Because the outer connection is y + project(...), and project is freshly
    initialized with kaiming-uniform, the residual term is small (~O(1/sqrt(nx))
    of the input scale). So mean(|output - input|) should be within a small
    multiplicative factor of mean(|input|).
    """
    torch.manual_seed(0)
    model = ResNetFML(nx=32, hidden=16, n_blocks=2)
    y = torch.randn(7, 32)
    out = model(y)
    assert out.shape == y.shape
    # Residual small relative to input
    input_scale = y.abs().mean().item()
    residual_scale = (out - y).abs().mean().item()
    assert residual_scale < 0.75 * input_scale


def test_rollout_shape_and_first_frame():
    torch.manual_seed(0)
    model = ResNetFML(nx=16, hidden=8, n_blocks=2)
    y0 = torch.randn(3, 16)
    traj = rollout(model, y0, n_steps=5)
    assert traj.shape == (3, 6, 16)
    assert torch.allclose(traj[:, 0], y0)


def test_rollout_determinism_on_cpu():
    """Same (model, y0, n_steps) must produce bitwise-identical rollouts on CPU."""
    torch.manual_seed(123)
    model = ResNetFML(nx=16, hidden=8, n_blocks=2)
    y0 = torch.randn(4, 16)
    t1 = rollout(model, y0, n_steps=20)
    t2 = rollout(model, y0, n_steps=20)
    assert torch.equal(t1, t2)


def test_rollout_restores_training_mode():
    """rollout() toggles model.eval() internally but must restore prior mode."""
    torch.manual_seed(0)
    model = ResNetFML(nx=8, hidden=4, n_blocks=1)
    model.train()
    _ = rollout(model, torch.randn(1, 8), n_steps=3)
    assert model.training is True
    model.eval()
    _ = rollout(model, torch.randn(1, 8), n_steps=3)
    assert model.training is False


def test_relative_l2_known_values():
    # Identical → 0 error
    x = torch.randn(5, 10)
    assert torch.allclose(relative_l2(x, x), torch.zeros(5), atol=1e-8)
    # Zero prediction → rel_l2 equals 1
    target = torch.randn(3, 10) + 2.0  # nonzero norm
    pred = torch.zeros_like(target)
    assert torch.allclose(relative_l2(pred, target), torch.ones(3), atol=1e-6)


def test_rollout_error_per_t_monotone_for_random_model():
    """Randomly-initialized model (far from truth) → rollout error typically grows
    over time. We assert that the error at the final step >= the error at t=1."""
    torch.manual_seed(0)
    model = ResNetFML(nx=32, hidden=16, n_blocks=2)
    # Ground-truth: pure decay y_{n+1} = 0.95 * y_n
    B, T = 8, 15
    target = [torch.randn(B, 32)]
    for _ in range(T):
        target.append(0.95 * target[-1])
    target = torch.stack(target, dim=1)  # (B, T+1, 32)
    pred = rollout(model, target[:, 0], n_steps=T)
    err_t = rollout_error_per_t(pred, target)
    assert err_t[0] == 0.0  # IC is identical by construction
    assert err_t[-1] >= err_t[1]  # grows or stays at least as large


def test_pair_dataset_length_and_indexing():
    traj = np.random.randn(10, 21, 32).astype(np.float32)
    ds = FlowMapPairDataset(traj)
    assert len(ds) == 10 * 20
    y_n, y_np1 = ds[0]
    assert torch.equal(y_n, torch.from_numpy(traj[0, 0]))
    assert torch.equal(y_np1, torch.from_numpy(traj[0, 1]))
    # Last pair of first trajectory
    y_n, y_np1 = ds[19]
    assert torch.equal(y_n, torch.from_numpy(traj[0, 19]))
    assert torch.equal(y_np1, torch.from_numpy(traj[0, 20]))
    # First pair of second trajectory
    y_n, _ = ds[20]
    assert torch.equal(y_n, torch.from_numpy(traj[1, 0]))


def test_mean_relative_l2_reduces_to_scalar():
    pred = torch.randn(4, 128)
    target = torch.randn(4, 128)
    out = mean_relative_l2(pred, target)
    assert out.dim() == 0


# ---------- K-step ablation tests ----------

def test_kstep_dataset_length_and_shape():
    traj = np.random.randn(6, 21, 32).astype(np.float32)  # 6 traj, 21 snapshots
    ds = FlowMapKStepDataset(traj, k_step=3)
    # starts_per_traj = 21 - 3 = 18
    assert len(ds) == 6 * 18
    y_start, y_future = ds[0]
    assert y_start.shape == (32,)
    assert y_future.shape == (3, 32)
    # y_start == traj[0, 0]; y_future == traj[0, 1..3]
    assert torch.equal(y_start, torch.from_numpy(traj[0, 0]))
    assert torch.equal(y_future, torch.from_numpy(traj[0, 1:4]))


def test_kstep_dataset_k_equals_1_matches_pair_dataset_semantically():
    """For K=1, FlowMapKStepDataset should expose the same pairs as FlowMapPairDataset,
    just with an explicit K dimension on the target."""
    traj = np.random.randn(4, 11, 8).astype(np.float32)
    pair_ds = FlowMapPairDataset(traj)
    k1_ds = FlowMapKStepDataset(traj, k_step=1)
    assert len(pair_ds) == len(k1_ds)
    for idx in [0, 1, 9, 10, 19, 20, len(pair_ds) - 1]:
        pair_y0, pair_y1 = pair_ds[idx]
        k1_y0, k1_y1 = k1_ds[idx]
        assert torch.equal(pair_y0, k1_y0)
        assert torch.equal(pair_y1, k1_y1.squeeze(0))


def test_kstep_dataset_rejects_too_large_K():
    traj = np.random.randn(2, 5, 3).astype(np.float32)
    with pytest.raises(ValueError):
        FlowMapKStepDataset(traj, k_step=5)  # 5 snapshots cannot form even one K=5 window


def test_kstep_forward_shape_and_equivalent_to_sequential_rollout():
    torch.manual_seed(0)
    model = ResNetFML(nx=16, hidden=8, n_blocks=2)
    y = torch.randn(3, 16)
    k = 4
    pred = kstep_forward(model, y, k=k)
    assert pred.shape == (3, k, 16)
    # Compare against a hand-unrolled reference:
    expected = []
    cur = y
    for _ in range(k):
        cur = model(cur)
        expected.append(cur)
    expected = torch.stack(expected, dim=1)
    assert torch.allclose(pred, expected, atol=0, rtol=0)


def test_kstep_forward_respects_gradient_flow():
    """Loss on later-step predictions must flow gradients to model params."""
    torch.manual_seed(0)
    model = ResNetFML(nx=8, hidden=4, n_blocks=1)
    y = torch.randn(2, 8, requires_grad=False)
    pred = kstep_forward(model, y, k=3)
    loss = pred[:, -1].pow(2).sum()  # only loss on the final step
    loss.backward()
    # Every parameter should have received a nonzero gradient
    for name, p in model.named_parameters():
        assert p.grad is not None, f"{name} has no grad"
        assert torch.any(p.grad != 0), f"{name} grad all zero"
