"""Train a ResNet-1D on precomputed IMU feature CSVs.

Example:
    python train.py --data "features(1).zip" --output results
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from imu_model import (
    FeatureDataset, ResNet1D, fit_normalizers, load_feature_bundle,
    normalize_inputs,
)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    targets, predictions, confidences = [], [], []

    for sequence, global_features, labels in loader:
        sequence = sequence.to(device)
        global_features = global_features.to(device)
        labels = labels.to(device)

        with torch.set_grad_enabled(training):
            logits = model(sequence, global_features)
            loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        probabilities = torch.softmax(logits.detach(), dim=1)
        predicted = probabilities.argmax(dim=1)
        total_loss += float(loss.item()) * len(labels)
        correct += int((predicted == labels).sum().item())
        total += len(labels)
        targets.extend(labels.detach().cpu().tolist())
        predictions.extend(predicted.cpu().tolist())
        confidences.extend(probabilities.max(dim=1).values.cpu().tolist())

    return (
        {
            "loss": total_loss / max(total, 1),
            "accuracy": accuracy_score(targets, predictions),
            "macro_f1": f1_score(targets, predictions, average="macro", zero_division=0),
        },
        np.asarray(targets),
        np.asarray(predictions),
        np.asarray(confidences),
    )


def save_visuals(history, matrix, class_names, output):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_loss"], label="Training loss", linewidth=2)
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss", linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Cross entropy loss", title="ResNet-1D | Loss by epoch")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "loss_curve.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["epoch"], history["train_accuracy"] * 100, label="Training accuracy", linewidth=2)
    ax.plot(history["epoch"], history["val_accuracy"] * 100, label="Validation accuracy", linewidth=2)
    ax.set(xlabel="Epoch", ylabel="Accuracy (%)", title="ResNet-1D | Accuracy by epoch", ylim=(0, 102))
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "accuracy_curve.png", dpi=170)
    plt.close(fig)

    for normalized in (False, True):
        arr = matrix.astype(float)
        if normalized:
            arr = arr / np.maximum(arr.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(9, 8))
        im = ax.imshow(arr, cmap="Blues", vmin=0, vmax=1 if normalized else None)
        ax.set_xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
        ax.set_yticks(np.arange(len(class_names)), class_names)
        ax.set(
            xlabel="Predicted MovementId",
            ylabel="True MovementId",
            title="Test confusion matrix (row-normalized)" if normalized else "Test confusion matrix (counts)",
        )
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                value = arr[i, j]
                label = f"{value:.2f}" if normalized else str(int(value))
                ax.text(
                    j, i, label, ha="center", va="center", fontsize=8,
                    color="white" if value > (0.5 if normalized else arr.max() / 2) else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        filename = "confusion_matrix_normalized.png" if normalized else "confusion_matrix.png"
        fig.savefig(output / filename, dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train ResNet-1D from IMU feature tables")
    parser.add_argument("--data", required=True, help="Feature ZIP archive or extracted feature directory")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.0015)
    parser.add_argument("--weight-decay", type=float, default=0.0008)
    parser.add_argument("--dropout", type=float, default=0.12)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.num_threads)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, flush=True)

    sequence, global_features, movement_ids, sequence_names, global_names = load_feature_bundle(args.data)
    classes = sorted(np.unique(movement_ids).astype(int).tolist())
    class_to_index = {class_id: index for index, class_id in enumerate(classes)}
    y = np.asarray([class_to_index[int(label)] for label in movement_ids], dtype=np.int64)
    sample_ids = np.arange(len(y))

    # The new feature bundle has no subject identifier. Use a reproducible,
    # class-stratified sample split (70/15/15); this is not a subject-held-out test.
    trainval_ids, test_ids = train_test_split(
        sample_ids, test_size=0.15, random_state=args.seed, stratify=y
    )
    train_ids, val_ids = train_test_split(
        trainval_ids,
        test_size=0.15 / 0.85,
        random_state=args.seed,
        stratify=y[trainval_ids],
    )

    seq_mean, seq_std, global_mean, global_std = fit_normalizers(
        sequence[train_ids], global_features[train_ids]
    )
    stats = (seq_mean, seq_std, global_mean, global_std)
    sequence_norm, global_norm = normalize_inputs(sequence, global_features, stats)

    split = np.full(len(y), "train", dtype=object)
    split[val_ids] = "validation"
    split[test_ids] = "test"
    pd.DataFrame({
        "row_index": sample_ids,
        "MovementId": movement_ids,
        "split": split,
    }).to_csv(output / "dataset_split.csv", index=False, encoding="utf-8-sig")

    mask_channels = [
        i for i, name in enumerate(sequence_names)
        if name in {"active_mask", "loss_mask"}
    ]
    noise_channels = [i for i in range(len(sequence_names)) if i not in mask_channels]

    train_dataset = FeatureDataset(
        sequence_norm[train_ids], global_norm[train_ids], y[train_ids],
        augment=True, noise_channels=noise_channels,
    )
    train_eval_dataset = FeatureDataset(
        sequence_norm[train_ids], global_norm[train_ids], y[train_ids]
    )
    val_dataset = FeatureDataset(sequence_norm[val_ids], global_norm[val_ids], y[val_ids])
    test_dataset = FeatureDataset(sequence_norm[test_ids], global_norm[test_ids], y[test_ids])

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    train_eval_loader = DataLoader(train_eval_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size * 2, shuffle=False, num_workers=0)

    model = ResNet1D(
        in_channels=sequence_norm.shape[1],
        global_dim=global_norm.shape[1],
        num_classes=len(classes),
        width=args.width,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=2e-5
    )

    checkpoint_path = output / "best_resnet1d_imu.pth"
    best_val_loss = float("inf")
    best_epoch = 0
    history = []
    start_time = time.monotonic()

    print(
        f"Samples={len(y)} | classes={classes} | sequence={sequence_norm.shape} "
        f"| global={global_norm.shape}",
        flush=True,
    )
    print(
        f"Split: train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}",
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        train_result, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_result, _, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()

        log = {
            "epoch": epoch,
            "train_loss": train_result["loss"],
            "val_loss": val_result["loss"],
            "train_accuracy": train_result["accuracy"],
            "val_accuracy": val_result["accuracy"],
            "train_macro_f1": train_result["macro_f1"],
            "val_macro_f1": val_result["macro_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(log)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss={log['train_loss']:.4f} acc={log['train_accuracy']:.3f} "
            f"| val loss={log['val_loss']:.4f} acc={log['val_accuracy']:.3f} "
            f"macroF1={log['val_macro_f1']:.3f}",
            flush=True,
        )

        if val_result["loss"] < best_val_loss - 0.0001:
            best_val_loss = val_result["loss"]
            best_epoch = epoch
            checkpoint = {
                "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "classes": classes,
                "sequence_channels": sequence_names,
                "global_features": global_names,
                "seq_mean": seq_mean.reshape(-1).tolist(),
                "seq_std": seq_std.reshape(-1).tolist(),
                "global_mean": global_mean.reshape(-1).tolist(),
                "global_std": global_std.reshape(-1).tolist(),
                "in_channels": int(sequence_norm.shape[1]),
                "global_dim": int(global_norm.shape[1]),
                "width": args.width,
                "dropout": args.dropout,
                "best_epoch": epoch,
                "seed": args.seed,
                "split_strategy": "stratified sample-level 70/15/15; no subject IDs in this feature bundle",
                "normalization": "train-only z-score, clipped to [-10, 10]",
                "excluded_global_scalar_columns": ["win_mode", "pad_head_n", "pad_tail_n"],
            }
            torch.save(checkpoint, checkpoint_path)

        if epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch={best_epoch})", flush=True)
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(output / "training_log.csv", index=False, encoding="utf-8-sig")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    train_final, _, _, _ = run_epoch(model, train_eval_loader, criterion, device)
    val_final, _, _, _ = run_epoch(model, val_loader, criterion, device)
    test_final, y_true, y_pred, confidences = run_epoch(model, test_loader, criterion, device)

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    class_names = [f"MovementId_{c}" for c in classes]
    matrix_df = pd.DataFrame(matrix, index=class_names, columns=class_names)
    matrix_df.index.name = "True / Predicted"
    matrix_df.to_csv(output / "confusion_matrix.csv", encoding="utf-8-sig")

    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(classes))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(
        output / "metrics_per_class.csv", index_label="class", encoding="utf-8-sig"
    )

    test_predictions = pd.DataFrame({
        "row_index": test_ids,
        "true_MovementId": [classes[i] for i in y_true],
        "predicted_MovementId": [classes[i] for i in y_pred],
        "confidence": confidences,
        "correct": y_true == y_pred,
    }).sort_values("row_index")
    test_predictions.to_csv(output / "test_predictions.csv", index=False, encoding="utf-8-sig")

    summary = {
        "architecture": "ResNet-1D with 6 residual blocks plus global-feature MLP fusion",
        "data_samples": int(len(y)),
        "num_classes": int(len(classes)),
        "classes_MovementId": classes,
        "sequence_channels": sequence_names,
        "sequence_channel_count": int(sequence_norm.shape[1]),
        "global_feature_count": int(global_norm.shape[1]),
        "time_steps": int(sequence_norm.shape[2]),
        "train_samples": int(len(train_ids)),
        "validation_samples": int(len(val_ids)),
        "test_samples": int(len(test_ids)),
        "split_strategy": "stratified sample-level 70/15/15, random_state=42",
        "subject_disjoint_test": False,
        "subject_split_note": "No subject identifier is present in the supplied feature CSVs; subject-independent evaluation is not possible from this bundle.",
        "best_epoch": int(best_epoch),
        "epochs_run": int(len(history)),
        "train_accuracy": float(train_final["accuracy"]),
        "validation_accuracy": float(val_final["accuracy"]),
        "test_accuracy": float(test_final["accuracy"]),
        "test_loss": float(test_final["loss"]),
        "test_macro_f1": float(report["macro avg"]["f1-score"]),
        "test_macro_precision": float(report["macro avg"]["precision"]),
        "test_macro_recall": float(report["macro avg"]["recall"]),
        "test_weighted_f1": float(report["weighted avg"]["f1-score"]),
        "test_weighted_precision": float(report["weighted avg"]["precision"]),
        "test_weighted_recall": float(report["weighted avg"]["recall"]),
        "elapsed_train_seconds": round(time.monotonic() - start_time, 2),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "seed": int(args.seed),
        "train_device": str(device),
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "dropout": args.dropout,
        "width": args.width,
        "max_epochs": args.epochs,
        "early_stopping_patience": args.patience,
    }
    (output / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame([{
        "split": "held_out_test",
        "accuracy": test_final["accuracy"],
        "precision_macro": summary["test_macro_precision"],
        "recall_macro": summary["test_macro_recall"],
        "f1_macro": summary["test_macro_f1"],
        "precision_weighted": summary["test_weighted_precision"],
        "recall_weighted": summary["test_weighted_recall"],
        "f1_weighted": summary["test_weighted_f1"],
        "support": len(test_ids),
    }]).to_csv(output / "metrics_overall.csv", index=False, encoding="utf-8-sig")

    save_visuals(history_df, matrix, class_names, output)

    print(
        "TEST RESULTS:",
        json.dumps({
            "best_epoch": best_epoch,
            "train_accuracy": summary["train_accuracy"],
            "validation_accuracy": summary["validation_accuracy"],
            "test_accuracy": summary["test_accuracy"],
            "test_macro_f1": summary["test_macro_f1"],
            "elapsed_train_seconds": summary["elapsed_train_seconds"],
        }, ensure_ascii=False, indent=2),
        flush=True,
    )
    print("Saved:", output.resolve(), flush=True)


if __name__ == "__main__":
    main()
