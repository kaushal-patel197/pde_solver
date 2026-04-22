"""Phase-1 MVP training loop — single-step MSE flow-map training.

No Hydra, no distributed, no wandb — just argparse and prints to stdout.
Checkpoints the final model and a training history JSON. Evaluation happens
in ``fml_bench.evaluate``.

Usage:
    python -m fml_bench.train \
        --data data/phase1_mvp.npz \
        --out  results/phase1_mvp \
        --epochs 500 --batch-size 256 --seed 0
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

from fml_bench.data.dataset import FlowMapPairDataset, load_phase1
from fml_bench.metrics import mean_relative_l2, rollout_error_per_t
from fml_bench.models.resnet_fml import ResNetFML
from fml_bench.rollout import rollout


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    err_t = rollout_error_per_t(pred, target)  # (T+1,)
    return {
        "rel_l2_at_T": float(err_t[-1].item()),
        "rel_l2_per_t": err_t.detach().cpu().numpy().tolist(),
        "pred": pred.detach().cpu(),
        "target": target.detach().cpu(),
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
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-rollout-every", type=int, default=50)
    p.add_argument("--smoke", action="store_true",
                   help="fast smoke-test knobs (few epochs, small batches)")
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

    train_ds = FlowMapPairDataset(train_traj.numpy())
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # CPU only; keep it simple
        drop_last=False,
    )

    model = ResNetFML(nx=nx, hidden=args.hidden, n_blocks=args.n_blocks).to(device)
    print(f"model: ResNetFML(nx={nx}, hidden={args.hidden}, n_blocks={args.n_blocks}) "
          f"→ {model.num_parameters():,} params")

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
        for y_n, y_np1 in train_loader:
            y_n = y_n.to(device)
            y_np1 = y_np1.to(device)
            pred = model(y_n)
            loss = torch.mean((pred - y_np1) ** 2)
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

    # Save artifacts
    ckpt_path = out_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "nx": nx,
                "hidden": args.hidden,
                "n_blocks": args.n_blocks,
                "seed": args.seed,
            },
        },
        ckpt_path,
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
                "n_params": model.num_parameters(),
                "data_path": str(args.data),
            },
            indent=2,
        )
    )
    print(f"training done in {wall:.1f}s → {ckpt_path}")


if __name__ == "__main__":
    main()
