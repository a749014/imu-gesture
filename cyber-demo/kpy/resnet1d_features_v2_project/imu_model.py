"""1D ResNet model and feature-table loader for the precomputed IMU feature bundle."""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

SEQ_FILES = [
    "seq_lin_acc.csv",
    "seq_gyro.csv",
    "seq_angle_rel.csv",
    "seq_magnitude.csv",
    "seq_axis_projection.csv",
    "seq_jerk.csv",
    "seq_gyro_rate.csv",
    "seq_masks.csv",
]
GLOBAL_FILES = [
    "global_scalars.csv",
    "global_events.csv",
    "global_stage4.csv",
]
SEQ_COLUMN_RE = re.compile(r"^(?P<name>.+)_(?P<index>\d{4})$")


def _read_csv_bundle(source: str | Path) -> dict[str, pd.DataFrame]:
    """Read required feature CSVs from a ZIP archive or extracted directory."""
    source = Path(source)
    tables: dict[str, pd.DataFrame] = {}
    required = set(SEQ_FILES + GLOBAL_FILES)

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            names = [n for n in archive.namelist() if Path(n).name in required]
            for name in names:
                base = Path(name).name
                if base not in tables:
                    with archive.open(name) as stream:
                        tables[base] = pd.read_csv(stream, skip_blank_lines=True)
    elif source.is_dir():
        for path in source.rglob("*.csv"):
            if path.name in required and path.name not in tables:
                tables[path.name] = pd.read_csv(path, skip_blank_lines=True)
    else:
        raise FileNotFoundError(f"Expected a feature ZIP or directory: {source}")

    missing = sorted(required - set(tables))
    if missing:
        raise FileNotFoundError(f"Feature bundle is missing required CSV files: {missing}")
    return tables


def load_feature_bundle(source: str | Path, require_labels: bool = True):
    """Return sequence [N,C,T], global [N,F], labels [N], and feature names.

    MovementId is used only as the target. For inference it may be omitted;
    in that case returned labels are filled with -1 and never used by the model.
    """
    tables = _read_csv_bundle(source)
    first = tables[SEQ_FILES[0]]
    has_label = "MovementId" in first.columns
    if require_labels and not has_label:
        raise ValueError("Training CSVs must contain a MovementId label column.")
    n = len(first)
    labels = first["MovementId"].to_numpy(dtype=np.int64) if has_label else np.full(n, -1, dtype=np.int64)

    sequence_channels = []
    sequence_names: list[str] = []
    for filename in SEQ_FILES:
        df = tables[filename]
        if len(df) != n:
            raise ValueError(f"{filename}: row count does not match other CSVs.")
        if has_label:
            if "MovementId" not in df.columns or not np.array_equal(df["MovementId"].to_numpy(dtype=np.int64), labels):
                raise ValueError(f"{filename}: MovementId order does not match other CSVs.")
        elif "MovementId" in df.columns:
            raise ValueError(f"{filename}: inconsistent MovementId column presence.")
        grouped: OrderedDict[str, list[tuple[int, str]]] = OrderedDict()
        for col in df.columns:
            if col == "MovementId":
                continue
            match = SEQ_COLUMN_RE.match(col)
            if match is None:
                raise ValueError(f"Unexpected sequence column name: {col}")
            grouped.setdefault(match.group("name"), []).append((int(match.group("index")), col))
        for name, indexed_columns in grouped.items():
            indexed_columns.sort(key=lambda item: item[0])
            indices = [item[0] for item in indexed_columns]
            if indices != list(range(400)):
                raise ValueError(f"{filename}/{name}: expected time indices 0000..0399.")
            values = df[[item[1] for item in indexed_columns]].to_numpy(dtype=np.float32)
            sequence_channels.append(values)
            sequence_names.append(name)

    sequence = np.stack(sequence_channels, axis=1).astype(np.float32)  # [N,C,400]

    # Global feature vectors. These three scalar columns are bookkeeping about
    # window construction, not gesture measurements, so they are deliberately
    # excluded. MovementId is always excluded from model inputs.
    global_parts = []
    global_names: list[str] = []
    for filename in GLOBAL_FILES:
        df = tables[filename]
        if len(df) != n:
            raise ValueError(f"{filename}: row count does not match other CSVs.")
        if has_label:
            if "MovementId" not in df.columns or not np.array_equal(df["MovementId"].to_numpy(dtype=np.int64), labels):
                raise ValueError(f"{filename}: MovementId order does not match other CSVs.")
        elif "MovementId" in df.columns:
            raise ValueError(f"{filename}: inconsistent MovementId column presence.")
        excluded = {"MovementId"}
        if filename == "global_scalars.csv":
            excluded.update({"win_mode", "pad_head_n", "pad_tail_n"})
        cols = [c for c in df.columns if c not in excluded]
        values = df[cols].to_numpy(dtype=np.float32)
        global_parts.append(values)
        global_names.extend([f"{Path(filename).stem}::{c}" for c in cols])

    global_features = np.concatenate(global_parts, axis=1).astype(np.float32)
    sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)
    global_features = np.nan_to_num(global_features, nan=0.0, posinf=0.0, neginf=0.0)

    if sequence.shape[1] != 22:
        raise ValueError(f"Expected 22 sequence channels, got {sequence.shape[1]}")
    if sequence.shape[2] != 400:
        raise ValueError(f"Expected 400 time steps, got {sequence.shape[2]}")
    return sequence, global_features, labels, sequence_names, global_names


def fit_normalizers(seq_train: np.ndarray, global_train: np.ndarray):
    seq_mean = seq_train.mean(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    seq_std = seq_train.std(axis=(0, 2), keepdims=True, dtype=np.float64).astype(np.float32)
    global_mean = global_train.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    global_std = global_train.std(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    return seq_mean, np.maximum(seq_std, 1e-5), global_mean, np.maximum(global_std, 1e-5)


def normalize_inputs(seq, global_features, stats):
    seq_mean, seq_std, global_mean, global_std = stats
    seq = np.clip((seq - seq_mean) / seq_std, -10.0, 10.0).astype(np.float32)
    global_features = np.clip((global_features - global_mean) / global_std, -10.0, 10.0).astype(np.float32)
    return seq, global_features


class FeatureDataset(Dataset):
    def __init__(self, seq, global_features, labels, augment=False, noise_channels=None):
        self.seq = torch.from_numpy(np.ascontiguousarray(seq, dtype=np.float32))
        self.global_features = torch.from_numpy(np.ascontiguousarray(global_features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.int64))
        self.augment = augment
        self.noise_channels = list(noise_channels or [])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        seq = self.seq[index]
        if self.augment and self.noise_channels:
            seq = seq.clone()
            # Same mild sensor-noise augmentation as the earlier pipeline.
            # Binary active/loss masks are kept intact.
            idx = self.noise_channels
            seq[idx] += torch.randn_like(seq[idx]) * 0.012
        return seq, self.global_features[index], self.labels[index]


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, dropout=0.10):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, stride=stride, padding=2, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if in_channels == out_channels and stride == 1
            else nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        )
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout1d(dropout)

    def forward(self, x):
        return self.dropout(self.relu(self.main(x) + self.shortcut(x)))


class ResNet1D(nn.Module):
    """Same six-block ResNet-1D backbone, with an auxiliary global-feature MLP."""
    def __init__(self, in_channels=22, global_dim=382, num_classes=10, width=32, dropout=0.12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(inplace=True),
        )
        self.layers = nn.Sequential(
            ResidualBlock1D(width, width, dropout=dropout),
            ResidualBlock1D(width, width, dropout=dropout),
            ResidualBlock1D(width, width * 2, stride=2, dropout=dropout),
            ResidualBlock1D(width * 2, width * 2, dropout=dropout),
            ResidualBlock1D(width * 2, width * 4, stride=2, dropout=dropout),
            ResidualBlock1D(width * 4, width * 4, dropout=dropout),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.global_encoder = nn.Sequential(
            nn.Linear(global_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width * 4 + 64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, sequence, global_features):
        seq_embedding = self.pool(self.layers(self.stem(sequence))).flatten(1)
        global_embedding = self.global_encoder(global_features)
        return self.classifier(torch.cat([seq_embedding, global_embedding], dim=1))


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = ResNet1D(
        in_channels=checkpoint["in_channels"],
        global_dim=checkpoint["global_dim"],
        num_classes=len(checkpoint["classes"]),
        width=checkpoint["width"],
        dropout=checkpoint["dropout"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint
