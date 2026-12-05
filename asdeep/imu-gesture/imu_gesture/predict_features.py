"""Predict with a late-fusion checkpoint on an offline feature directory.

The input directory must contain the same row-aligned CSV files used for
training (``seq_lin_acc.csv``, ``seq_gyro.csv``, ``seq_angle_rel.csv``,
``seq_masks.csv``, ``global_scalars.csv`` and ``global_stage4.csv``).

Example:
    python -m imu_gesture.predict_features --features features \
        --checkpoint runs/features-xxx/model.pt --out predictions.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .features_data import FeatureDataset, FeatureScalers, load_feature_table
from .model import load_checkpoint


def _scalers_from_checkpoint(ckpt: dict) -> FeatureScalers:
    """Rebuild :class:`FeatureScalers` from a fusion checkpoint."""
    return FeatureScalers(
        seq_mean=np.asarray(ckpt["mean"], dtype=np.float32),
        seq_std=np.asarray(ckpt["std"], dtype=np.float32),
        glob_mean=np.asarray(ckpt["global_mean"], dtype=np.float32),
        glob_std=np.asarray(ckpt["global_std"], dtype=np.float32),
        glob_clip_lo=np.asarray(ckpt["global_clip_lo"], dtype=np.float32),
        glob_clip_hi=np.asarray(ckpt["global_clip_hi"], dtype=np.float32),
    )


@torch.no_grad()
def predict_table(table, loaded: dict, device: torch.device, batch_size: int = 256):
    """Run the fusion model over every row of a feature table.

    Parameters:
        table: :class:`FeatureTable` loaded from the feature directory.
        loaded: Output of :func:`imu_gesture.model.load_checkpoint`.
        device: Torch device.
        batch_size: Inference batch size.

    Returns:
        ``(pred, probs)`` where ``pred`` is ``(N,)`` class indices and ``probs``
        is ``(N, num_classes)``.

    Example:
        pred, probs = predict_table(table, loaded, torch.device("cpu"))
    """
    model, ckpt = loaded["model"].to(device), loaded["ckpt"]
    model.eval()
    expected = list(ckpt["global_columns"])
    if expected != table.columns:
        index = [table.columns.index(column) for column in expected]
        table = replace(
            table,
            global_features=table.global_features[:, index],
            columns=expected,
        )
    scalers = _scalers_from_checkpoint(ckpt)
    dataset = FeatureDataset(table.seq, table.global_features, table.y, scalers)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    predictions, probabilities = [], []
    for x_seq, x_glob, _ in loader:
        logits = model(x_seq.to(device), x_glob.to(device))
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        probabilities.append(prob)
        predictions.append(prob.argmax(axis=1))
    return np.concatenate(predictions), np.concatenate(probabilities)


def main() -> None:
    """Parse the CLI, run inference and write a JSON prediction list."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help="feature table directory")
    parser.add_argument("--checkpoint", required=True, help="fusion model.pt")
    parser.add_argument("--out", default="features_predictions.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    loaded = load_checkpoint(args.checkpoint, device=args.device)
    ckpt = loaded["ckpt"]
    if ckpt.get("arch") != "fusion":
        raise ValueError(
            "this checkpoint is not a fusion model; use imu_gesture.predict_features "
            "only with checkpoints trained by imu_gesture.train_features"
        )
    table = load_feature_table(args.features)
    pred, probs = predict_table(table, loaded, torch.device(args.device), args.batch)
    gestures = ckpt["config"]["gestures"]
    result = []
    for i, index in enumerate(pred):
        result.append(
            {
                "trial_id": table.group_ids[i],
                "movement_id": int(index) + 1,
                "label": gestures[int(index)].get("label", gestures[int(index)]["name"]),
                "confidence": float(probs[i, index]),
                "probabilities": [float(value) for value in probs[i]],
            }
        )
    Path(args.out).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Predicted {len(result)} windows -> {args.out}")


if __name__ == "__main__":
    main()
