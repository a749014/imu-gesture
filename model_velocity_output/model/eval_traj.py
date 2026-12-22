"""Evaluate a trained VelocityNet checkpoint and draw WritingRing-style figures.

Outputs (in --run directory):
    metrics.json          test metrics (overwritten with eval results)
    test_strokes.csv      per-stroke errors
    cdf_norm_err.png      CDF of normalized trajectory error (paper Fig. 4a)
    recon_samples.png     ground truth vs reconstructed strokes (paper Fig. 5)
    training_curve.png    train/val loss over epochs
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from net import VelocityNet
from wr_data import load_all, Scaler, split_samples
from wr_metrics import evaluate, predict_window, strokes_from_mask, stroke_metrics

# pick a CJK font if available so Chinese labels render; fall back to English
def _setup_font():
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return True
        except Exception:
            continue
    return False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=r"work\runs\traj_s42")
    p.add_argument("--data-root", default=r"C:\Users\dyc\Desktop\data")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def plot_cdf(norm_errs, abs_cm, out_path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, vals, xlabel, title, mean_v in (
            (ax[0], norm_errs, r"Normalized error  (mean $\|\hat{p}-p\| / L$)",
             "Normalized trajectory error", np.mean(norm_errs)),
            (ax[1], abs_cm, "Absolute error (cm)",
             "Absolute trajectory error", np.mean(abs_cm))):
        v = np.sort(np.asarray(vals))
        y = np.arange(1, len(v) + 1) / len(v)
        a.plot(v, y, lw=2)
        a.axvline(mean_v, ls="--", color="tab:red", lw=1)
        a.set_xlabel(xlabel)
        a.set_ylabel("Fraction of strokes ≤ x")
        a.set_title(f"{title}\nmean {mean_v:.4f}, median {np.median(v):.4f}, n={len(v)}")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_samples(model, samples, strokes, scaler, seg_len, device, out_path):
    """Plot a handful of reconstructed strokes across the error range."""
    # choose strokes closest to a spread of normalized errors
    rows = sorted(strokes, key=lambda r: r["norm_err"])
    targets = [0.02, 0.04, 0.06, 0.09, 0.14, 0.22, 0.35, 0.5]
    picked, used = [], set()
    for t in targets:
        for r in rows:
            if r["norm_err"] >= t and id(r) not in used:
                used.add(id(r))
                picked.append(r)
                break
    if len(picked) < 8:
        picked = [rows[int(i * (len(rows) - 1) / 7)] for i in range(8)]

    lookup = {(s.user, s.action, s.sid): s for s in samples}
    cache = {}
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2))
    for ax, r in zip(axes.ravel(), picked):
        key = (r["user"], r["action"], r["sid"])
        s = lookup[key]
        if key not in cache:
            cache[key] = predict_window(model, s, scaler, seg_len, device)
        vp, y, mask, vm, vgt, dt = cache[key]
        a, b = r["start"], r["end"]
        gt = y[a:b] - y[a]
        pred = np.cumsum(vp[a:b], axis=0) * dt
        pred = pred - pred[0]
        ax.plot(gt[:, 0], gt[:, 1], "k-", lw=1.8, label="GT")
        ax.plot(pred[:, 0], pred[:, 1], "r--", lw=1.5, label="Reconstructed")
        ax.set_aspect("equal")
        ax.set_title(f"norm err = {r['norm_err']:.3f}\n{r['user']} a{r['action']} s{r['sid']}", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.axis("off")
    handles, labels = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_history(hist_csv, out_path):
    rows = list(csv.DictReader(open(hist_csv)))
    ep = [int(r["epoch"]) for r in rows]
    tr = [float(r["train_loss"]) for r in rows]
    va = [float(r["val_loss"]) for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ep, tr, label="train (masked MSE, normalized)")
    ax.plot(ep, va, label="val (masked MSE, normalized)")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    pts = [(int(r["epoch"]), float(r["val_norm_err"])) for r in rows if r["val_norm_err"]]
    if pts:
        ax2.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color="tab:green",
                 label="val normalized error")
        ax2.set_ylabel("val normalized error", color="tab:green")
    ax.set_title("VelocityNet training")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    run = args.run
    cfg = json.load(open(os.path.join(run, "config.json")))
    seed = cfg["seed"] if args.seed is None else args.seed
    ck = torch.load(os.path.join(run, "model.pt"), map_location=args.device, weights_only=False)
    model = VelocityNet(n_channels=6, hidden=cfg["hidden"], dropout=cfg["dropout"]).to(args.device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    scaler = Scaler.from_dict(ck["scaler"])

    samples = load_all(args.data_root)
    tr, va, te = split_samples(samples, seed=seed)
    res, rows = evaluate(model, te, scaler, None, args.device)
    mp = os.path.join(run, "metrics.json")
    metrics = json.load(open(mp)) if os.path.exists(mp) else {}
    metrics.setdefault("best_epoch", ck.get("epoch"))
    metrics["test"] = res
    metrics["test_protocol"] = "full sample, per-stroke normalized error"
    print(json.dumps(res, indent=1))

    with open(os.path.join(run, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(run, "test_strokes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    zh = _setup_font()
    norm_errs = [r["norm_err"] for r in rows]
    abs_cm = [r["abs_err_m"] * 100 for r in rows]
    plot_cdf(norm_errs, abs_cm, os.path.join(run, "cdf_norm_err.png"))
    plot_samples(model, samples, rows, scaler, None, args.device,
                 os.path.join(run, "recon_samples.png"))
    hist = os.path.join(run, "history.csv")
    if os.path.exists(hist):
        plot_history(hist, os.path.join(run, "training_curve.png"))
    print("figures written to", run)


if __name__ == "__main__":
    main()