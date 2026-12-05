"""Data loading and synchronized augmentation for the late-fusion model.

The base rows come from the offline ``features/`` tables:

* ``seq_lin_acc.csv`` + ``seq_gyro.csv`` -> six-channel sequence branch;
* ``global_scalars.csv`` statistics/angle/intensity subset -> 153 features;
* ``global_stage4.csv`` -> 60 features.

Training windows are augmented in the sensor domain and the global features
are re-extracted from the augmented window with
:mod:`imu_gesture.feature_extract`, so both branches always describe the same
signal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .data import rotation_matrix
from .feature_extract import FS, WINDOW, extract_global_features

_BOOKKEEPING = {"win_mode", "pad_head_n", "pad_tail_n"}
_SPECTRAL_SUFFIX = re.compile(
    r"_(domfreq|centroid|bandwidth|rolloff|flatness|entropy|flux_mean|"
    r"flux_max|flux_std|band[1-5])$"
)


def select_feature_columns(
    scalar_columns, stage_columns
) -> tuple[list[str], list[str]]:
    """Select the statistics/angle/intensity and stage4 feature columns.

    Parameters:
        scalar_columns: Column names of ``global_scalars.csv``.
        stage_columns: Column names of ``global_stage4.csv``.

    Returns:
        ``(stats_columns, stage_columns)`` in the original CSV order.  The
        first list contains 153 columns, the second all 60 stage columns.

    Example:
        stats, stage = select_feature_columns(gs.columns, st.columns)
        len(stats), len(stage)  # (153, 60)
    """
    stats: list[str] = []
    for column in scalar_columns:
        if column == "MovementId" or column in _BOOKKEEPING:
            continue
        if _SPECTRAL_SUFFIX.search(column):
            continue
        if "wpack_" in column or "wcoef_" in column:
            continue
        if column.endswith("_ac_max") or column.endswith("_ac_lag"):
            continue
        if column.startswith("corr_") or column.startswith("phase_"):
            continue
        stats.append(column)
    stages = [column for column in stage_columns if column != "MovementId"]
    return stats, stages


def _read_csv(path: Path) -> pd.DataFrame:
    """Read one feature CSV with the same encoding fallbacks as the pipeline."""
    return pd.read_csv(path, encoding="utf-8-sig")


def _sequence_blocks(frame: pd.DataFrame, n_out: int) -> np.ndarray:
    """Reshape an axis-major feature CSV into ``(N, T, 3)``.

    The extractor writes ``x[0:T]``, ``y[T:2T]``, ``z[2T:3T]``; this helper
    turns that back into a time-major array.

    Example:
        acc = _sequence_blocks(seq_lin_acc, 400)  # (N, 400, 3)
    """
    values = frame.drop(columns=["MovementId"]).to_numpy(np.float32)
    if values.shape[1] != 3 * n_out:
        raise ValueError(
            f"expected {3 * n_out} sequence columns, got {values.shape[1]}"
        )
    return values.reshape(len(frame), 3, n_out).transpose(0, 2, 1)


@dataclass
class FeatureTable:
    """Row-aligned feature table used by the fusion model."""

    seq: np.ndarray          # (N, T, 6): lin_acc(g) + gyro(deg/s)
    angle: np.ndarray        # (N, T, 3): relative angle (deg)
    valid: np.ndarray        # (N, T): False = zero-padded / invalid
    global_features: np.ndarray  # (N, 213)
    y: np.ndarray            # (N,) class index 0..9
    source_labels: np.ndarray    # (N,) MovementId 1..10
    columns: list[str]       # global feature names, in matrix order
    stats_columns: list[str]
    stage_columns: list[str]
    group_ids: list[str]

    @property
    def n_classes(self) -> int:
        """Number of classes present in ``source_labels``."""
        return int(len(np.unique(self.source_labels)))

    @property
    def window(self) -> int:
        """Window length in samples."""
        return int(self.seq.shape[1])


def load_feature_table(feature_dir: str | Path) -> FeatureTable:
    """Load the six row-aligned feature files needed by the fusion model.

    Parameters:
        feature_dir: Directory containing ``seq_*.csv`` and ``global_*.csv``.

    Returns:
        A :class:`FeatureTable` with sequence, angle, validity, global features,
        labels and column metadata.

    Raises:
        ValueError: If the row counts or labels of the CSV files disagree.

    Example:
        table = load_feature_table("features")
        table.seq.shape, table.global_features.shape
    """
    root = Path(feature_dir)
    lin_acc = _read_csv(root / "seq_lin_acc.csv")
    gyro = _read_csv(root / "seq_gyro.csv")
    angle = _read_csv(root / "seq_angle_rel.csv")
    masks = _read_csv(root / "seq_masks.csv")
    scalars = _read_csv(root / "global_scalars.csv")
    stages = _read_csv(root / "global_stage4.csv")

    frames = [lin_acc, gyro, angle, masks, scalars, stages]
    n_rows = len(lin_acc)
    labels = lin_acc["MovementId"].to_numpy(np.int64)
    for frame in frames[1:]:
        if len(frame) != n_rows:
            raise ValueError("feature CSV row counts disagree")
        if not np.array_equal(frame["MovementId"].to_numpy(np.int64), labels):
            raise ValueError("feature CSV MovementId columns disagree")

    n_out = (lin_acc.shape[1] - 1) // 3
    if n_out <= 0:
        raise ValueError("seq_lin_acc has no sequence columns")
    if masks.shape[1] - 1 != 2 * n_out:
        raise ValueError("seq_masks must contain active_mask and loss_mask blocks")

    acc = _sequence_blocks(lin_acc, n_out)
    gyr = _sequence_blocks(gyro, n_out)
    ang = _sequence_blocks(angle, n_out)
    seq = np.concatenate([acc, gyr], axis=2).astype(np.float32)

    mask_values = masks.drop(columns=["MovementId"]).to_numpy(np.float32)
    # The second block is loss_mask: 1 means zero-padded / invalid.
    valid = mask_values[:, n_out:] < 0.5

    stats_columns, stage_columns = select_feature_columns(
        scalars.columns, stages.columns
    )
    glob = np.concatenate(
        [
            scalars[stats_columns].to_numpy(np.float32),
            stages[stage_columns].to_numpy(np.float32),
        ],
        axis=1,
    )
    glob = np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0)

    group_ids = [f"{root.name}#group-{i + 1:05d}" for i in range(n_rows)]
    return FeatureTable(
        seq=seq,
        angle=ang.astype(np.float32),
        valid=valid,
        global_features=glob,
        y=(labels - 1).astype(np.int64),
        source_labels=labels,
        columns=stats_columns + stage_columns,
        stats_columns=stats_columns,
        stage_columns=stage_columns,
        group_ids=group_ids,
    )


def _resample_array(values: np.ndarray, n: int) -> np.ndarray:
    """Linearly resample a ``(T, C)`` array to ``n`` samples."""
    pos = np.linspace(0.0, len(values) - 1.0, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(values) - 1)
    w = (pos - i0)[:, None]
    return (values[i0] * (1.0 - w) + values[i1] * w).astype(np.float32)


def _resample_valid(valid: np.ndarray, n: int) -> np.ndarray:
    """Resample a boolean validity mask and threshold it at 0.5."""
    values = _resample_array(valid.astype(np.float32)[:, None], n)[:, 0]
    return values >= 0.5


def _roll_zero(values: np.ndarray, shift: int) -> np.ndarray:
    """Shift ``values`` by ``shift`` samples and zero-fill the wrapped part."""
    out = np.zeros_like(values)
    if shift > 0:
        out[shift:] = values[:-shift]
    elif shift < 0:
        out[:shift] = values[-shift:]
    else:
        out[:] = values
    return out


def augment_window_sync(
    acc: np.ndarray,
    gyro: np.ndarray,
    ang_rel: np.ndarray,
    valid: np.ndarray,
    rng: np.random.Generator,
    *,
    acc_noise_g: float = 0.003,
    gyro_noise_dps: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Augment one window and keep sensor channels and validity aligned.

    The operations mirror the useful parts of ``imu_gesture.data.augment_window``:
    amplitude scaling, small 3-D rotation, Gaussian noise, duty-cycle/time
    stretch with zero padding, and a small time roll.  The same transform is
    applied to acceleration, gyro and relative angle, so global features
    re-extracted afterwards describe the augmented sequence.

    Parameters:
        acc: ``(T, 3)`` linear acceleration in ``g``.
        gyro: ``(T, 3)`` angular velocity in ``deg/s``.
        ang_rel: ``(T, 3)`` relative angle in ``deg``.
        valid: ``(T,)`` boolean validity mask.
        rng: NumPy random generator.
        acc_noise_g: Acceleration noise standard deviation in ``g``.
        gyro_noise_dps: Gyro noise standard deviation in ``deg/s``.

    Returns:
        ``(acc, gyro, ang_rel, valid)`` with the same shapes as the inputs.

    Example:
        rng = np.random.default_rng(0)
        a, w, ang, v = augment_window_sync(acc, gyro, angle, valid, rng)
    """
    acc = np.asarray(acc, dtype=np.float32).copy()
    gyro = np.asarray(gyro, dtype=np.float32).copy()
    ang = np.asarray(ang_rel, dtype=np.float32).copy()
    valid = np.asarray(valid, dtype=bool).copy()
    valid[~valid] = False

    # Amplitude scaling: angle follows gyro so the physical relation is kept.
    if rng.random() < 0.5:
        s_acc = float(rng.uniform(0.9, 1.1))
        s_gyro = float(rng.uniform(0.9, 1.1))
        acc *= s_acc
        gyro *= s_gyro
        ang *= s_gyro

    # Small body-frame rotation; applied to angle as a vector approximation.
    if rng.random() < 0.5:
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis) + 1e-9
        rot = rotation_matrix(axis, np.deg2rad(rng.uniform(-12.0, 12.0)))
        rot = rot.astype(np.float32)
        acc = acc @ rot.T
        gyro = gyro @ rot.T
        ang = ang @ rot.T

    if rng.random() < 0.5:
        acc += rng.normal(0.0, acc_noise_g, size=acc.shape).astype(np.float32) * valid[:, None]
    if rng.random() < 0.5:
        gyro += rng.normal(0.0, gyro_noise_dps, size=gyro.shape).astype(np.float32) * valid[:, None]

    acc[~valid] = 0.0
    gyro[~valid] = 0.0
    ang[~valid] = 0.0

    # Duty-cycle / time stretch: compress the action into part of the window.
    if rng.random() < 0.7:
        ratio = float(rng.uniform(0.25, 1.0))
        n = max(16, int(round(len(acc) * ratio)))
        start = int(rng.integers(0, len(acc) - n + 1))
        acc_s = np.zeros_like(acc)
        gyro_s = np.zeros_like(gyro)
        ang_s = np.zeros_like(ang)
        valid_s = np.zeros_like(valid)
        acc_s[start:start + n] = _resample_array(acc, n)
        gyro_s[start:start + n] = _resample_array(gyro, n)
        ang_s[start:start + n] = _resample_array(ang, n)
        valid_s[start:start + n] = _resample_valid(valid, n)
        acc, gyro, ang, valid = acc_s, gyro_s, ang_s, valid_s

    # Small time roll; zero padding keeps invalid samples invalid.
    if rng.random() < 0.5:
        shift = int(rng.integers(-12, 13))
        acc = _roll_zero(acc, shift)
        gyro = _roll_zero(gyro, shift)
        ang = _roll_zero(ang, shift)
        valid = _roll_zero(valid, shift)

    acc[~valid] = 0.0
    gyro[~valid] = 0.0
    ang[~valid] = 0.0
    return acc, gyro, ang, valid


def _feature_vector(feats: dict, columns: list[str]) -> np.ndarray:
    """Turn an extracted feature dictionary into a fixed-order vector."""
    missing = [column for column in columns if column not in feats]
    if missing:
        raise KeyError(f"feature extractor missing columns: {missing[:5]}")
    vector = np.asarray([feats[column] for column in columns], dtype=np.float32)
    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def build_augmented_training_set(
    table: FeatureTable,
    train_index: np.ndarray,
    copies: int,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the base training rows plus synchronized augmented copies.

    Parameters:
        table: Output of :func:`load_feature_table`.
        train_index: Row indices used for training.
        copies: Number of augmented copies per base training row.
        seed: RNG seed; each copy gets a deterministic stream.
        verbose: Print progress every 500 augmented rows.

    Returns:
        ``(seq, global_features, y)`` where ``seq`` is ``(M, T, 6)`` and
        ``global_features`` is ``(M, 213)``.

    Example:
        seq, glob, y = build_augmented_training_set(table, tr, copies=2)
    """
    train_index = np.asarray(train_index, dtype=np.int64)
    if copies < 0:
        raise ValueError("copies must be >= 0")

    seq_parts = [table.seq[train_index]]
    glob_parts = [table.global_features[train_index]]
    y_parts = [table.y[train_index]]

    for copy in range(copies):
        rng = np.random.default_rng([seed, copy])
        seq_aug = np.empty_like(table.seq[train_index])
        glob_aug = np.empty_like(table.global_features[train_index])
        for j, row in enumerate(train_index):
            acc = table.seq[row, :, :3]
            gyro = table.seq[row, :, 3:]
            ang = table.angle[row]
            valid = table.valid[row]
            a_aug, g_aug, ang_aug, v_aug = augment_window_sync(
                acc, gyro, ang, valid, rng
            )
            seq_aug[j] = np.concatenate([a_aug, g_aug], axis=1)
            feats = extract_global_features(a_aug, g_aug, ang_aug, v_aug, FS)
            glob_aug[j] = _feature_vector(feats, table.columns)
            if verbose and (j + 1) % 500 == 0:
                print(f"[aug] copy {copy + 1}/{copies}: {j + 1}/{len(train_index)}")
        seq_parts.append(seq_aug)
        glob_parts.append(glob_aug)
        y_parts.append(table.y[train_index])

    return (
        np.concatenate(seq_parts, axis=0).astype(np.float32),
        np.concatenate(glob_parts, axis=0).astype(np.float32),
        np.concatenate(y_parts, axis=0).astype(np.int64),
    )


@dataclass
class FeatureScalers:
    """Separate normalization statistics for the sequence and global branches."""

    seq_mean: np.ndarray
    seq_std: np.ndarray
    glob_mean: np.ndarray
    glob_std: np.ndarray
    glob_clip_lo: np.ndarray
    glob_clip_hi: np.ndarray

    def transform_seq(self, seq: np.ndarray) -> np.ndarray:
        """Standardize a sequence array with the stored channel statistics."""
        mean = np.asarray(self.seq_mean, dtype=np.float32).reshape(-1)
        std = np.asarray(self.seq_std, dtype=np.float32).reshape(-1)
        return ((seq - mean) / std).astype(np.float32)

    def transform_glob(self, glob: np.ndarray) -> np.ndarray:
        """Clip and standardize a global feature matrix."""
        clipped = np.clip(glob, self.glob_clip_lo, self.glob_clip_hi)
        return ((clipped - self.glob_mean) / self.glob_std).astype(np.float32)


def fit_scalers(seq_train: np.ndarray, glob_train: np.ndarray) -> FeatureScalers:
    """Fit sequence/global scalers on the training rows only.

    Global features are clipped to their 1st/99th percentile before computing
    the mean and standard deviation, because ``range``/``absmax`` are heavy
    tailed.

    Parameters:
        seq_train: ``(N, T, 6)`` training sequence windows.
        glob_train: ``(N, F)`` training global features.

    Returns:
        A :class:`FeatureScalers` instance.

    Example:
        scalers = fit_scalers(seq_tr, glob_tr)
    """
    seq_mean = seq_train.mean(axis=(0, 1)).astype(np.float32)
    seq_std = seq_train.std(axis=(0, 1)).astype(np.float32)
    seq_std[seq_std < 1e-6] = 1.0

    glob = np.nan_to_num(glob_train, nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.percentile(glob, 1.0, axis=0).astype(np.float32)
    hi = np.percentile(glob, 99.0, axis=0).astype(np.float32)
    hi = np.maximum(hi, lo + 1e-6)
    clipped = np.clip(glob, lo, hi)
    glob_mean = clipped.mean(axis=0).astype(np.float32)
    glob_std = clipped.std(axis=0).astype(np.float32)
    glob_std[glob_std < 1e-6] = 1.0
    return FeatureScalers(
        seq_mean=seq_mean,
        seq_std=seq_std,
        glob_mean=glob_mean,
        glob_std=glob_std,
        glob_clip_lo=lo,
        glob_clip_hi=hi,
    )


class FeatureDataset(Dataset):
    """Dataset returning ``(6 x 400, 213, label)`` tensors for fusion training."""

    def __init__(
        self,
        seq: np.ndarray,
        glob: np.ndarray,
        y: np.ndarray,
        scalers: FeatureScalers,
    ):
        """Store arrays and scalers.

        Parameters:
            seq: ``(N, T, 6)`` sequence windows.
            glob: ``(N, F)`` global features.
            y: ``(N,)`` class indices.
            scalers: Fitted :class:`FeatureScalers`.

        Example:
            ds = FeatureDataset(seq, glob, y, scalers)
        """
        self.seq = np.asarray(seq, dtype=np.float32)
        self.glob = np.asarray(glob, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64)
        self.scalers = scalers

    def __len__(self) -> int:
        """Return the number of windows."""
        return len(self.y)

    def __getitem__(self, index: int):
        """Return one standardized sequence/global/label tuple."""
        seq = self.scalers.transform_seq(self.seq[index])
        glob = self.scalers.transform_glob(self.glob[index])
        return (
            torch.from_numpy(np.ascontiguousarray(seq.T)).float(),
            torch.from_numpy(np.ascontiguousarray(glob)).float(),
            int(self.y[index]),
        )
