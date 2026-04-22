"""Compare a set of K-step training runs on the Phase-1 test set.

Given run directories at ``results/phase1_kstep/K<k>/`` each containing
``model.pt`` + ``history.json`` + ``train_meta.json`` (written by
``fml_bench.train``), this script

  * evaluates each checkpoint on the held-out test split,
  * writes a summary table (JSON + Markdown),
  * writes a rollout-error-vs-horizon overlay (all K's on one axis),
  * writes a rollout-gallery overlay (CN vs each K on the same test trajectories
    and time snapshots).

Example:

    python -m fml_bench.compare_kstep \
        --data data/phase1_mvp.npz \
        --runs results/phase1_kstep/K1 results/phase1_kstep/K3 results/phase1_kstep/K5 \
        --out  results/phase1_kstep/comparison
"""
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


def _load_model(run_dir: Path) -> tuple[ResNetFML, dict]:
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    cfg = ck["config"]
    model = ResNetFML(nx=cfg["nx"], hidden=cfg["hidden"], n_blocks=cfg["n_blocks"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg


def _eval_run(
    run_dir: Path,
    test_traj: torch.Tensor,
) -> dict:
    model, cfg = _load_model(run_dir)
    n_rollout_steps = test_traj.shape[1] - 1

    y_n = test_traj[:, :-1].reshape(-1, test_traj.shape[-1])
    y_np1 = test_traj[:, 1:].reshape(-1, test_traj.shape[-1])
    with torch.no_grad():
        one_step = float(mean_relative_l2(model(y_n), y_np1).item())

    pred = rollout(model, test_traj[:, 0], n_steps=n_rollout_steps)
    err_t = rollout_error_per_t(pred, test_traj).cpu().numpy()

    meta = json.loads((run_dir / "train_meta.json").read_text())
    return {
        "run_dir": str(run_dir),
        "k_step": cfg["k_step"],
        "wall_seconds": meta.get("wall_seconds"),
        "n_params": meta.get("n_params"),
        "seed": cfg.get("seed", 0),
        "one_step_rel_l2": one_step,
        "rel_l2_per_t": err_t.tolist(),
        "rel_l2_at_T": float(err_t[-1]),
        "rel_l2_at_t2": float(err_t[len(err_t) // 2 - 1])
            if len(err_t) >= 2 else float(err_t[-1]),
        "pred_traj": pred.cpu().numpy(),
    }


def _plot_error_overlay(results: list[dict], dt: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=120)
    for r in results:
        err = np.array(r["rel_l2_per_t"])
        t = np.arange(err.shape[0]) * dt
        ax.semilogy(t, err, lw=1.5, label=f"K = {r['k_step']}")
    ax.set_xlabel("rollout time $t$")
    ax.set_ylabel(r"mean rel-$L^2$ error (log)")
    ax.set_title("K-step training loss — rollout error vs horizon (held-out test)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title="training loss")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_gallery_overlay(
    results: list[dict],
    target: np.ndarray,       # (B, T+1, Nx)
    x: np.ndarray,
    dt: float,
    traj_indices: list[int],
    snap_times: list[float],
    out_path: Path,
) -> None:
    n_rows = len(traj_indices)
    n_cols = len(snap_times)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.7 * n_cols, 2.3 * n_rows),
                             dpi=120, sharex=True)
    if n_rows == 1:
        axes = np.array([axes])
    if n_cols == 1:
        axes = axes[:, None]

    color_by_k = {1: "tab:red", 3: "tab:orange", 5: "tab:green",
                  10: "tab:purple"}
    snap_ix = [int(round(t / dt)) for t in snap_times]

    for r, traj_idx in enumerate(traj_indices):
        for c, (t, k) in enumerate(zip(snap_times, snap_ix)):
            ax = axes[r, c]
            ax.plot(x, target[traj_idx, k], "k-", lw=1.5, label="CN (truth)")
            for res in results:
                pred = res["pred_traj"]
                col = color_by_k.get(res["k_step"], None)
                ax.plot(x, pred[traj_idx, k], "--", color=col, lw=1.1,
                        label=f"K={res['k_step']}")
            if r == 0:
                ax.set_title(f"t = {t:.2f}")
            if c == 0:
                ax.set_ylabel(f"traj {traj_idx}")
            ax.grid(True, alpha=0.3)
            if r == 0 and c == n_cols - 1:
                ax.legend(fontsize=8, loc="best")

    fig.suptitle("Held-out rollouts — CN vs ResNet-FML at varying K-step losses",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _markdown_table(results: list[dict], dt: float) -> str:
    hdr = ("| K | one-step rel-$L^2$ | rollout rel-$L^2$ at $t=2.5$ | "
           "rollout rel-$L^2$ at $T=5.0$ | wall clock | params |\n")
    sep = "|---|---|---|---|---|---|\n"
    lines = [hdr, sep]
    for r in sorted(results, key=lambda d: d["k_step"]):
        err = np.array(r["rel_l2_per_t"])
        n_steps = len(err) - 1
        mid_ix = n_steps // 2
        lines.append(
            f"| {r['k_step']} | {r['one_step_rel_l2']:.3e} | {err[mid_ix]:.3e} | "
            f"{err[-1]:.3e} | {r['wall_seconds']:.0f} s | {r['n_params']:,} |\n"
        )
    return "".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--runs", nargs="+", required=True,
                   help="run directories, one per K value")
    p.add_argument("--out", type=str, required=True,
                   help="directory for comparison outputs")
    p.add_argument("--dt", type=float, default=5.0 / 200)
    p.add_argument("--n-gallery", type=int, default=3)
    args = p.parse_args()

    bundle = load_phase1(args.data)
    test_traj = torch.from_numpy(bundle.trajectories[bundle.test_idx])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = [_eval_run(Path(d), test_traj) for d in args.runs]
    results_by_k = sorted(results, key=lambda r: r["k_step"])

    _plot_error_overlay(results_by_k, dt=args.dt,
                        out_path=out_dir / "error_vs_t_overlay.png")

    n_test = test_traj.shape[0]
    traj_indices = [int(i) for i in np.linspace(0, n_test - 1, args.n_gallery).astype(int)]
    snap_times = [0.0, 1.0, 2.5, 4.0, 5.0]
    _plot_gallery_overlay(
        results_by_k,
        target=test_traj.cpu().numpy(),
        x=bundle.x,
        dt=args.dt,
        traj_indices=traj_indices,
        snap_times=snap_times,
        out_path=out_dir / "rollout_gallery_overlay.png",
    )

    # Serialize: drop the heavy pred_traj before writing JSON
    serializable = []
    for r in results_by_k:
        rr = {k: v for k, v in r.items() if k != "pred_traj"}
        serializable.append(rr)
    (out_dir / "summary.json").write_text(json.dumps(serializable, indent=2))
    (out_dir / "summary.md").write_text(_markdown_table(results_by_k, args.dt))

    for r in results_by_k:
        err_t = np.array(r["rel_l2_per_t"])
        print(f"K={r['k_step']}  one-step={r['one_step_rel_l2']:.3e}  "
              f"rollout@t=2.5={err_t[len(err_t)//2-1]:.3e}  "
              f"rollout@T=5={err_t[-1]:.3e}  "
              f"wall={r['wall_seconds']:.0f}s")


if __name__ == "__main__":
    main()
