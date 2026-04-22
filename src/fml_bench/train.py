"""Phase-1 (MVP + K-step ablation) training loop.

Training runs minimize the K-step unrolled MSE loss

    L(θ) = (1/K) · Σ_{k=1..K} ‖Φ_θ^k(y_n) − y_{n+k}‖²

where Φ_θ is the ResNet flow map and Φ_θ^k is k applications. K=1 reduces to
the single-step loss the poster describes (and matches the Phase-1-MVP
baseline in docs/phase1_mvp/). K>1 is the RT-ResNet / RS-ResNet formulation
from Qin-Wu-Xiu (2018, arXiv:1811.05537) that the Churchill-Xiu (2023)
poster did not adopt; whether it helps on 1D RD is empirically open —
Lippe et al. (PDE-Refiner, arXiv:2308.05732) found the related pushforward
trick does *not* help on Kuramoto–Sivashinsky.

Usage:
    python -m fml_bench.train \
        --data data/phase1_mvp.npz \
        --out  results/phase1_kstep/K3 \
        --epochs 500 --batch-size 256 --seed 0 --k-step 3
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fml_bench.data.dataset import FlowMapKStepDataset, load_phase1
from fml_bench.metrics import mean_relative_l2, rollout_error_per_t
from fml_bench.models.resnet_fml import ResNetFML
from fml_bench.rollout import rollout


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def kstep_forward(model: torch.nn.Module, y_start: torch.Tensor, k: int) -> torch.Tensor:
    """Unroll the model k steps from y_start. Returns (B, k, nx)."""
    preds = []
    y = y_start
    for _ in range(k):
        y = model(y)
        preds.append(y)
    return torch.stack(preds, dim=1)


def one_step_eval(model: torch.nn.Module, trajectories: torch.Tensor) -> float:
    """Mean one-step rel-L2 over all (y_n, y_{n+1}) pairs in trajectories (N, T+1, Nx)."""
    y_n = trajectories[:, :-1].reshape(-1, trajectories.shape[-1])
    y_np1 = trajectories[:, 1:].reshape(-1, trajectories.shape[-1])
    model.eval()
    with torch.no_grad():
        pred = model(y_n)
        return float(mean_relative_l2(pred, y_np1).item())


def rollout_eval(
    model: torch.nn.Module,
    trajectories: torch.Tensor,
    n_steps: int,
) -> dict:
    """Full-horizon rollout eval on the given trajectories (N, T+1, Nx)."""
    y0 = trajectories[:, 0]
    pred = rollout(model, y0, n_steps=n_steps)
    target = trajectories
    err_t = rollout_error_per_t(pred, target)
    return {
        "rel_l2_at_T": float(err_t[-1].item()),
        "rel_l2_per_t": err_t.detach().cpu().numpy().tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-6)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--hidden", type=int, default=40)
    p.add_argument("--n-blocks", type=int, default=4)
    p.add_argument("--k-step", type=int, default=1,
                   help="rollout horizon used in the training loss (K=1 is the poster baseline)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-rollout-every", type=int, default=50)
    p.add_argument("--smoke", action="store_true",
                   help="fast smoke-test knobs (few epochs)")
    args = p.parse_args()

    if args.smoke:
        args.epochs = 3
        args.val_rollout_every = 1

    set_seed(args.seed)
    device = torch.device("cpu")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_phase1(args.data)
    train_traj = torch.from_numpy(bundle.trajectories[bundle.train_idx])
    val_traj = torch.from_numpy(bundle.trajectories[bundle.val_idx])
    n_rollout_steps = train_traj.shape[1] - 1
    nx = train_traj.shape[-1]

    train_ds = FlowMapKStepDataset(train_traj.numpy(), k_step=args.k_step)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )

    model = ResNetFML(nx=nx, hidden=args.hidden, n_blocks=args.n_blocks).to(device)
    print(f"model: ResNetFML(nx={nx}, hidden={args.hidden}, n_blocks={args.n_blocks}) "
          f"→ {model.num_parameters():,} params;  K-step = {args.k_step}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.min_lr
    )

    history: dict[str, list] = {
        "epoch": [],
        "train_mse": [],
        "val_one_step_rel_l2": [],
        "val_rollout_rel_l2": [],
        "val_rollout_epoch": [],
        "lr": [],
    }

    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for y_start, y_future in train_loader:
            y_start = y_start.to(device)
            y_future = y_future.to(device)  # (B, K, nx)
            pred = kstep_forward(model, y_start, k=args.k_step)  # (B, K, nx)
            loss = torch.mean((pred - y_future) ** 2)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}: {loss}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip is not None and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(loss.item())
        sched.step()

        train_mse = float(np.mean(losses))
        val_one_step = one_step_eval(model, val_traj.to(device))

        history["epoch"].append(epoch)
        history["train_mse"].append(train_mse)
        history["val_one_step_rel_l2"].append(val_one_step)
        history["lr"].append(opt.param_groups[0]["lr"])

        val_roll_str = ""
        if (epoch + 1) % args.val_rollout_every == 0 or epoch == args.epochs - 1:
            val_roll = rollout_eval(model, val_traj.to(device), n_steps=n_rollout_steps)
            history["val_rollout_rel_l2"].append(val_roll["rel_l2_at_T"])
            history["val_rollout_epoch"].append(epoch)
            val_roll_str = f"  val_rollout_relL2={val_roll['rel_l2_at_T']:.4e}"

        if epoch == 0 or (epoch + 1) % 25 == 0 or epoch == args.epochs - 1:
            print(f"[ep {epoch+1:4d}/{args.epochs}] "
                  f"train_mse={train_mse:.4e}  val_one_step_relL2={val_one_step:.4e}"
                  f"{val_roll_str}  lr={opt.param_groups[0]['lr']:.2e}")

    wall = time.time() - t_start

    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "nx": nx,
                "hidden": args.hidden,
                "n_blocks": args.n_blocks,
                "seed": args.seed,
                "k_step": args.k_step,
            },
        },
        out_dir / "model.pt",
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "train_meta.json").write_text(
        json.dumps(
            {
                "wall_seconds": wall,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "seed": args.seed,
                "k_step": args.k_step,
                "n_params": model.num_parameters(),
                "data_path": str(args.data),
            },
            indent=2,
        )
    )
    print(f"training done in {wall:.1f}s → {out_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
