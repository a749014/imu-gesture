"""Train VelocityNet (2 TCN + 1 LSTM) to regress fingertip velocity.

Follows WritingRing Sec. 5.3.2: long fixed-length segments (15000 frames,
zero-padded at the start when shorter, centre-cropped when longer), batch 16,
Adam lr 1e-3, MSE loss masked to contact frames. Usage::

    python train_traj.py --data-root C:\\Users\\dyc\\Desktop\\data \
        --out work\\runs\\traj_s42 --epochs 60 --batch 16 --seg-len 15000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from net import VelocityNet
from wr_data import load_all, fit_scaler, split_samples, SegmentDataset
from wr_metrics import evaluate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=r"C:\Users\dyc\Desktop\data")
    p.add_argument("--out", default=r"work\runs\traj_s42")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seg-len", type=int, default=15000)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--amp", action="store_true", help="bf16 autocast")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--min-align-score", type=float, default=0.0,
                   help="drop samples below this process_log align score")
    p.add_argument("--metric-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=12)
    return p.parse_args()


def masked_mse(pred, target, mask):
    """pred/target (B, 2, L), mask (B, L) bool -> scalar MSE on valid frames."""
    err = ((pred - target) ** 2).sum(1)          # (B, L)
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    print("loading data ...", flush=True)
    samples = load_all(args.data_root, min_align_score=args.min_align_score)
    tr, va, te = split_samples(samples, seed=args.seed)
    scaler = fit_scaler(tr)
    print(f"samples {len(samples)}  train {len(tr)}  val {len(va)}  test {len(te)}",
          flush=True)

    tr_ds = SegmentDataset(tr, scaler, seg_len=args.seg_len, train=True, seed=args.seed)
    va_ds = SegmentDataset(va, scaler, seg_len=args.seg_len, train=False)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                       drop_last=False, pin_memory=(device == "cuda"))
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                       pin_memory=(device == "cuda"))

    model = VelocityNet(n_channels=6, hidden=args.hidden, dropout=args.dropout).to(device)
    n_params = model.count_parameters()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"VelocityNet params {n_params:,}  device {device}", flush=True)

    cfg = vars(args).copy()
    cfg.update({"n_params": n_params, "device": device,
                "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
                "receptive_field": model.receptive_field,
                "scaler": scaler.to_dict(),
                "channels": ["lin_acc_x", "lin_acc_y", "lin_acc_z",
                             "gyro_x", "gyro_y", "gyro_z"]})
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)

    hist_path = os.path.join(args.out, "history.csv")
    with open(hist_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss", "val_norm_err", "lr", "seconds"])

    best_val = float("inf")
    best_epoch = -1
    bad = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        te0 = time.time()
        model.train()
        tr_ds.set_epoch(epoch)
        run_loss, run_n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for step, (x, v, m, _) in enumerate(tr_dl):
            x, v, m = x.to(device, non_blocking=True), v.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=args.amp):
                pred = model(x).transpose(1, 2)       # (B, 2, L)
                loss = masked_mse(pred.float(), v, m)
                loss_scaled = loss / args.grad_accum
            loss_scaled.backward()
            if (step + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach()) * int(m.sum())
            run_n += int(m.sum())
        if (step + 1) % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        train_loss = run_loss / max(run_n, 1)

        model.eval()
        vloss, vn = 0.0, 0
        with torch.no_grad():
            for x, v, m, _ in va_dl:
                x, v, m = x.to(device), v.to(device), m.to(device)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=args.amp):
                    pred = model(x).transpose(1, 2)
                err = ((pred.float() - v) ** 2).sum(1)
                vloss += float((err * m).sum())
                vn += int(m.sum())
        val_loss = vloss / max(vn, 1)

        val_metric = ""
        if epoch % args.metric_every == 0 or epoch == args.epochs:
            res, _ = evaluate(model, va, scaler, args.seg_len, device)
            val_metric = f"{res['norm_err']['mean']:.4f}"
            print(f"  [val] norm_err mean {res['norm_err']['mean']:.4f} "
                  f"median {res['norm_err']['median']:.4f}  "
                  f"abs {res['abs_err_cm']['mean']:.3f} cm  "
                  f"vel_rmse {res['vel_rmse_mms']:.2f} mm/s", flush=True)

        dt = time.time() - te0
        with open(hist_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                    val_metric, f"{opt.param_groups[0]['lr']:.2e}", f"{dt:.1f}"])
        print(f"epoch {epoch:3d}/{args.epochs}  train {train_loss:.6f}  val {val_loss:.6f}  "
              f"({dt:.1f}s)", flush=True)

        if val_loss < best_val - 1e-5:
            best_val, best_epoch, bad = val_loss, epoch, 0
            torch.save({"model_state": model.state_dict(),
                        "scaler": scaler.to_dict(),
                        "config": {"hidden": args.hidden, "dropout": args.dropout,
                                   "kernel_size": 5, "n_channels": 6},
                        "epoch": epoch}, os.path.join(args.out, "model.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch} (best {best_epoch})", flush=True)
                break

    # final test evaluation with the best checkpoint
    ck = torch.load(os.path.join(args.out, "model.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state"])
    res, rows = evaluate(model, te, scaler, None, device)
    metrics = {"best_epoch": best_epoch, "epochs_run": epoch,
               "train_seconds": round(time.time() - t0, 1), "test": res}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    with open(os.path.join(args.out, "test_strokes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(metrics, indent=1), flush=True)


if __name__ == "__main__":
    main()