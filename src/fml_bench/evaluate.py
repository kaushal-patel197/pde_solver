"""Load a trained checkpoint, run full test-set eval, produce Phase-1 plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from fml_bench.data.dataset import load_phase1
from fml_bench.metrics import mean_relative_l2, rollout_error_per_t
from fml_bench.models.resnet_fml import ResNetFML
from fml_bench.rollout import rollout


def _load_model(ckpt_path: Path) -> ResNetFML:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = ResNetFML(nx=cfg["nx"], hidden=cfg["hidden"], n_blocks=cfg["n_blocks"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def _plot_training_curves(history: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    ax[0].semilogy(history["epoch"], history["train_mse"], label="train MSE")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("train loss (MSE, log)")
    ax[0].grid(True, which="both", alpha=0.3)
    ax[0].legend()
    ax[0].set_title("Training loss")

    ax[1].semilogy(history["epoch"], history["val_one_step_rel_l2"],
                   label="val one-step rel-$L^2$")
    if history["val_rollout_rel_l2"]:
        ax[1].semilogy(history["val_rollout_epoch"], history["val_rollout_rel_l2"],
                       "o-", label=r"val rollout rel-$L^2$ at $T$")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel(r"rel-$L^2$ (log)")
    ax[1].grid(True, which="both", alpha=0.3)
    ax[1].legend()
    ax[1].set_title("Validation error")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_rollout_gallery(
    pred: np.ndarray,     # (B, T+1, Nx)
    target: np.ndarray,   # (B, T+1, Nx)
    x: np.ndarray,        # (Nx,)
    dt: float,
    indices: list[int],
    snap_times: list[float],
    out_path: Path,
) -> None:
    n_rows = len(indices)
    n_cols = len(snap_times)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 2.3 * n_rows),
                             dpi=120, sharex=True)
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes[:, None]

    snap_ix = [int(round(t / dt)) for t in snap_times]
    for r, traj_idx in enumerate(indices):
        for c, (t, k) in enumerate(zip(snap_times, snap_ix)):
            ax = axes[r, c]
            ax.plot(x, target[traj_idx, k], "k-", lw=1.5, label="CN (truth)")
            ax.plot(x, pred[traj_idx, k], "r--", lw=1.2, label="ResNet-FML")
            if r == 0:
                ax.set_title(f"t = {t:.2f}")
            if c == 0:
                ax.set_ylabel(f"traj {traj_idx}")
            ax.grid(True, alpha=0.3)
            if r == 0 and c == n_cols - 1:
                ax.legend(fontsize=8, loc="best")

    fig.suptitle("Held-out rollout — CN ground truth vs ResNet-FML", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_error_vs_t(err_t: np.ndarray, dt: float, out_path: Path) -> None:
    t = np.arange(err_t.shape[0]) * dt
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    ax.semilogy(t, err_t, "r-", label="ResNet-FML rollout rel-$L^2$")
    ax.set_xlabel("rollout time $t$")
    ax.set_ylabel(r"mean rel-$L^2$ error (log)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("Rollout error vs horizon (held-out test set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--run", type=str, required=True,
                   help="run directory containing model.pt + history.json")
    p.add_argument("--dt", type=float, default=5.0 / 200,
                   help="time step (matches data/generate.py default: T/Nt)")
    p.add_argument("--n-gallery", type=int, default=4)
    args = p.parse_args()

    run_dir = Path(args.run)
    model = _load_model(run_dir / "model.pt")
    history = json.loads((run_dir / "history.json").read_text())

    bundle = load_phase1(args.data)
    test_traj = torch.from_numpy(bundle.trajectories[bundle.test_idx])
    n_rollout_steps = test_traj.shape[1] - 1

    # One-step eval on test
    y_n = test_traj[:, :-1].reshape(-1, test_traj.shape[-1])
    y_np1 = test_traj[:, 1:].reshape(-1, test_traj.shape[-1])
    with torch.no_grad():
        pred_one = model(y_n)
        one_step_rel_l2 = float(mean_relative_l2(pred_one, y_np1).item())

    # Full rollout on test
    y0 = test_traj[:, 0]
    pred_traj = rollout(model, y0, n_steps=n_rollout_steps)
    err_t = rollout_error_per_t(pred_traj, test_traj).cpu().numpy()
    rollout_rel_l2_at_T = float(err_t[-1])

    # Plots
    _plot_training_curves(history, run_dir / "training_curves.png")
    _plot_error_vs_t(err_t, dt=args.dt, out_path=run_dir / "error_vs_t.png")

    # Pick n_gallery trajectories spread across the test set
    n_test = test_traj.shape[0]
    gallery_idx = [int(i) for i in np.linspace(0, n_test - 1, args.n_gallery).astype(int)]
    snap_times = [0.0, 1.0, 2.0, 3.5, 5.0]
    _plot_rollout_gallery(
        pred_traj.cpu().numpy(),
        test_traj.cpu().numpy(),
        bundle.x,
        dt=args.dt,
        indices=gallery_idx,
        snap_times=snap_times,
        out_path=run_dir / "rollout_gallery.png",
    )

    metrics = {
        "test_one_step_rel_l2": one_step_rel_l2,
        "test_rollout_rel_l2_at_T": rollout_rel_l2_at_T,
        "test_rollout_rel_l2_per_t": err_t.tolist(),
        "n_test_trajectories": int(n_test),
        "n_rollout_steps": int(n_rollout_steps),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Brief summary to stdout
    print(f"test one-step rel-L2:       {one_step_rel_l2:.4e}")
    print(f"test rollout rel-L2 at T:   {rollout_rel_l2_at_T:.4e}")
    print(f"figures → {run_dir}/")
    print(f"metrics → {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
