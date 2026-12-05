"""Train the late-fusion gesture model on the offline feature tables.

The model receives two inputs per window:

* ``(6, 400)`` sequence: linear acceleration xyz + gyro xyz;
* ``(213,)`` global features: statistics/angle/intensity (153) + stage4 (60).

Training augmentation is applied to the sensor window, then the global block is
re-extracted from the augmented window, so the two branches never see
inconsistent views.

Example:
    python -m imu_gesture.train_features --features features --epochs 40
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .config import load_config
from .data import split_random
from .features_data import (
    FeatureDataset,
    FeatureScalers,
    FeatureTable,
    build_augmented_training_set,
    fit_scalers,
    load_feature_table,
)
from .model import build_fusion_model, save_checkpoint
from .train import _set_cjk_font, plot_confusion


@torch.no_grad()
def predict_fusion(model: nn.Module, loader: DataLoader, device: torch.device):
    """Run the fusion model over a loader.

    Parameters:
        model: ``FusionNet`` in eval mode.
        loader: Yields ``(x_seq, x_glob, y)`` batches.
        device: Torch device.

    Returns:
        ``(pred, true, probs)`` NumPy arrays.

    Example:
        pred, true, probs = predict_fusion(model, loader, torch.device("cpu"))
    """
    model.eval()
    all_pred, all_true, all_prob = [], [], []
    for x_seq, x_glob, y in loader:
        logits = model(x_seq.to(device), x_glob.to(device))
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        all_prob.append(prob)
        all_pred.append(prob.argmax(axis=1))
        all_true.append(y.numpy())
    return (
        np.concatenate(all_pred),
        np.concatenate(all_true),
        np.concatenate(all_prob),
    )


def train_one_fusion(
    cfg,
    table: FeatureTable,
    train_index: np.ndarray,
    val_index: np.ndarray,
    test_index: np.ndarray,
    args: argparse.Namespace,
):
    """Train one fusion model and return its test metrics.

    Parameters:
        cfg: Loaded :class:`imu_gesture.config.Config` (10 classes).
        table: Base feature table.
        train_index: Base training row indices.
        val_index: Validation row indices (never augmented).
        test_index: Test row indices (never augmented).
        args: Parsed CLI arguments.

    Returns:
        ``(model, probs, metrics, pred, true, scalers, train_arrays)``.

    Example:
        model, probs, metrics, pred, true, scalers, arrays = train_one_fusion(
            cfg, table, tr, va, te, args)
    """
    n_classes = cfg.n_classes
    copies = 0 if args.no_aug else args.aug_copies

    seq_tr, glob_tr, y_tr = build_augmented_training_set(
        table, train_index, copies, seed=args.seed, verbose=args.verbose
    )
    seq_va, glob_va = table.seq[val_index], table.global_features[val_index]
    seq_te, glob_te = table.seq[test_index], table.global_features[test_index]
    y_va, y_te = table.y[val_index], table.y[test_index]

    scalers = fit_scalers(seq_tr, glob_tr)
    ds_tr = FeatureDataset(seq_tr, glob_tr, y_tr, scalers)
    ds_va = FeatureDataset(seq_va, glob_va, y_va, scalers)
    ds_te = FeatureDataset(seq_te, glob_te, y_te, scalers)
    ld_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True)
    ld_va = DataLoader(ds_va, batch_size=256, shuffle=False)
    ld_te = DataLoader(ds_te, batch_size=256, shuffle=False)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = build_fusion_model(
        n_classes,
        in_ch=seq_tr.shape[-1],
        n_global=glob_tr.shape[-1],
    ).to(device)

    counts = np.bincount(y_tr, minlength=n_classes).astype(float)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.5, 4.0)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs)
    )

    best_f1, best_state, best_epoch, patience = -1.0, None, -1, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for x_seq, x_glob, y in ld_tr:
            x_seq, x_glob, y = x_seq.to(device), x_glob.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_seq, x_glob)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        scheduler.step()

        val_pred, val_true, _ = predict_fusion(model, ld_va, device)
        val_f1 = f1_score(val_true, val_pred, average="macro", zero_division=0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": loss_sum / max(total, 1),
                "train_acc": correct / max(total, 1),
                "val_macro_f1": float(val_f1),
            }
        )
        if args.verbose:
            print(
                f"  epoch {epoch:3d}  loss={loss_sum / max(total, 1):.4f}  "
                f"acc={correct / max(total, 1):.3f}  val_f1={val_f1:.3f}",
                flush=True,
            )
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, patience = float(val_f1), epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    test_pred, test_true, probs = predict_fusion(model, ld_te, device)
    metrics = {
        "cv": "stratified-row-holdout",
        "best_epoch": best_epoch,
        "val_macro_f1": float(best_f1),
        "test_macro_f1": float(f1_score(test_true, test_pred, average="macro", zero_division=0)),
        "test_accuracy": float(accuracy_score(test_true, test_pred)),
        "test_weighted_f1": float(
            f1_score(test_true, test_pred, average="weighted", zero_division=0)
        ),
        "per_class_f1": {
            cfg.gestures[i].label: float(value)
            for i, value in enumerate(
                f1_score(
                    test_true,
                    test_pred,
                    average=None,
                    labels=np.arange(n_classes),
                    zero_division=0,
                )
            )
        },
        "n_train_base": int(len(train_index)),
        "n_train_total": int(len(y_tr)),
        "n_val": int(len(val_index)),
        "n_test": int(len(test_index)),
        "aug_copies": int(copies),
        "history": history,
    }
    return model, probs, metrics, test_pred, test_true, scalers, (seq_tr, glob_tr, y_tr)


def main() -> None:
    """Parse the CLI, train the fusion model and write all artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", default="features", help="feature table directory")
    parser.add_argument("--config", default="config/gestures.json")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--aug-copies",
        type=int,
        default=2,
        help="synchronized augmented copies per training window (0 disables)",
    )
    parser.add_argument(
        "--no-aug",
        action="store_true",
        help="disable synchronized augmentation (ablation baseline)",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.aug_copies < 0:
        parser.error("--aug-copies must be non-negative")
    torch.set_num_threads(args.threads)

    cfg = load_config(args.config)
    table = load_feature_table(args.features)
    cfg.window_size = table.window
    cfg.sample_rate = 200
    cfg.accel_unit = "g"
    cfg.gyro_unit = "deg"
    cfg.gravity_compensation = False
    if cfg.n_classes != 10:
        raise ValueError("the feature tables contain 10 classes; use a 10-class config")
    if table.n_classes != 10:
        raise ValueError(f"expected 10 classes, found {table.n_classes}")

    print(
        f"[data] rows={len(table.y)} window={table.window} "
        f"seq={table.seq.shape} global={table.global_features.shape} "
        f"classes={np.bincount(table.y, minlength=10).tolist()}",
        flush=True,
    )
    tr, va, te = split_random(table.y, test_ratio=0.2, val_ratio=0.2, seed=args.seed)
    print(
        f"[split] train={len(tr)} val={len(va)} test={len(te)} "
        f"(row-level stratified; no subject ids in features)",
        flush=True,
    )

    out_dir = Path(args.out) / time.strftime("features-%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, probs, metrics, pred, true, scalers, train_arrays = train_one_fusion(
        cfg, table, tr, va, te, args
    )
    seq_tr, glob_tr, y_tr = train_arrays

    cm = confusion_matrix(true, pred, labels=np.arange(cfg.n_classes))
    np.save(out_dir / "confusion_matrix.npy", cm)
    _set_cjk_font()
    plot_confusion(cm, cfg.labels(), out_dir / "confusion_matrix.png")

    save_checkpoint(
        out_dir / "model.pt",
        model,
        cfg.to_dict(),
        scalers.seq_mean,
        scalers.seq_std,
        extra={
            "preprocessing": {
                "version": "feature-fusion-v1",
                "feature_dir": str(Path(args.features).resolve()),
                "seq_channels": ["lin_acc_x", "lin_acc_y", "lin_acc_z",
                                 "gyro_x", "gyro_y", "gyro_z"],
                "seq_units": {"lin_acc": "g", "gyro": "deg/s"},
                "global_units": "same as global_scalars.csv / global_stage4.csv",
                "augmentation": {
                    "enabled": not args.no_aug,
                    "copies": 0 if args.no_aug else args.aug_copies,
                    "synchronized_feature_extraction": True,
                },
            },
            "metrics": {k: v for k, v in metrics.items() if k != "history"},
        },
        arch="fusion",
        n_global=glob_tr.shape[-1],
        global_columns=table.columns,
        global_mean=scalers.glob_mean,
        global_std=scalers.glob_std,
        global_clip_lo=scalers.glob_clip_lo,
        global_clip_hi=scalers.glob_clip_hi,
    )
    cfg.save(out_dir / "config_used.json")

    (out_dir / "data_report.json").write_text(
        json.dumps(
            {
                "feature_dir": str(Path(args.features).resolve()),
                "rows": int(len(table.y)),
                "window": int(table.window),
                "seq_shape": list(table.seq.shape),
                "global_shape": list(table.global_features.shape),
                "class_counts": np.bincount(table.y, minlength=10).tolist(),
                "stats_columns": table.stats_columns,
                "stage_columns": table.stage_columns,
                "n_global": len(table.columns),
                "augmentation": {
                    "enabled": not args.no_aug,
                    "copies": 0 if args.no_aug else args.aug_copies,
                    "synchronized_feature_extraction": True,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "split.json").write_text(
        json.dumps(
            {
                "train": [table.group_ids[i] for i in tr],
                "validation": [table.group_ids[i] for i in va],
                "test": [table.group_ids[i] for i in te],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "test_predictions.json").write_text(
        json.dumps(
            [
                {
                    "trial_id": table.group_ids[i],
                    "true_id": int(true_id) + 1,
                    "predicted_id": int(pred_id) + 1,
                    "confidence": float(prob.max()),
                }
                for i, true_id, pred_id, prob in zip(te, true, pred, probs)
            ],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[result]")
    print(f"  test accuracy   = {metrics['test_accuracy']:.4f}")
    print(f"  test macro-F1   = {metrics['test_macro_f1']:.4f}")
    print(f"  best epoch      = {metrics['best_epoch']}")
    print(
        "\n"
        + classification_report(
            true,
            pred,
            labels=np.arange(cfg.n_classes),
            target_names=cfg.labels(),
            digits=3,
            zero_division=0,
        )
    )
    print(f"[save] {out_dir}")


if __name__ == "__main__":
    main()
