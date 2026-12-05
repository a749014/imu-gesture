"""Predict MovementId classes from a new precomputed feature ZIP/directory.

Single row:
    python predict.py --model best_resnet1d_imu.pth --data new_features.zip --row 0

All rows:
    python predict.py --model best_resnet1d_imu.pth --data new_features.zip --output predictions.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from imu_model import load_checkpoint, load_feature_bundle, normalize_inputs


def predict_features(model_path, data_path, row=None, device="cpu"):
    model, checkpoint = load_checkpoint(model_path, device=device)
    sequence, global_features, labels, sequence_names, global_names = load_feature_bundle(
        data_path, require_labels=False
    )

    if sequence_names != checkpoint["sequence_channels"]:
        raise ValueError("Sequence feature channels do not match the channels used during training.")
    if global_names != checkpoint["global_features"]:
        raise ValueError("Global feature columns do not match the columns used during training.")

    if row is not None:
        if row < 0 or row >= len(sequence):
            raise IndexError(f"row must be between 0 and {len(sequence)-1}")
        selected = np.asarray([row], dtype=np.int64)
    else:
        selected = np.arange(len(sequence), dtype=np.int64)

    stats = (
        np.asarray(checkpoint["seq_mean"], dtype=np.float32).reshape(1, -1, 1),
        np.asarray(checkpoint["seq_std"], dtype=np.float32).reshape(1, -1, 1),
        np.asarray(checkpoint["global_mean"], dtype=np.float32).reshape(1, -1),
        np.asarray(checkpoint["global_std"], dtype=np.float32).reshape(1, -1),
    )
    seq_norm, global_norm = normalize_inputs(sequence[selected], global_features[selected], stats)

    with torch.inference_mode():
        logits = model(
            torch.from_numpy(seq_norm).to(device),
            torch.from_numpy(global_norm).to(device),
        )
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()

    classes = checkpoint["classes"]
    predicted_indices = probabilities.argmax(axis=1)
    rows = []
    for local_i, source_i in enumerate(selected):
        pred = int(classes[int(predicted_indices[local_i])])
        confidence = float(probabilities[local_i, predicted_indices[local_i]])
        item = {
            "row_index": int(source_i),
            "predicted_MovementId": pred,
            "confidence": round(confidence, 6),
        }
        if labels[source_i] >= 0:
            item["true_MovementId"] = int(labels[source_i])
            item["correct"] = bool(labels[source_i] == pred)
        item["probabilities"] = {
            str(classes[j]): round(float(probabilities[local_i, j]), 6)
            for j in np.argsort(-probabilities[local_i])
        }
        rows.append(item)
    return rows


def main():
    parser = argparse.ArgumentParser(description="ResNet-1D inference from IMU feature tables")
    parser.add_argument("--model", default="best_resnet1d_imu.pth")
    parser.add_argument("--data", required=True, help="New feature ZIP archive or extracted feature directory")
    parser.add_argument("--row", type=int, default=None, help="Optional zero-based row index; omit to predict every row")
    parser.add_argument("--output", default="predictions.csv", help="CSV output path when predicting all rows")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    results = predict_features(args.model, args.data, row=args.row, device=device)
    if args.row is not None:
        print(json.dumps(results[0], ensure_ascii=False, indent=2))
    else:
        output = Path(args.output)
        flat = [{k: v for k, v in item.items() if k != "probabilities"} for item in results]
        pd.DataFrame(flat).to_csv(output, index=False, encoding="utf-8-sig")
        print(f"Predicted {len(results)} rows; saved to {output.resolve()}")
        print(json.dumps(results[:3], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
