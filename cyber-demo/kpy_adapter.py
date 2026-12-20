"""Adapters for KPY's G2/G5 ResNet checkpoints and feature contract."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, stats

from lqc_adapter import CHANNELS as BASE_CHANNELS
from lqc_adapter import sequence_from_window as base_sequence_from_window
from model_registry import LABELS

FS = 200.0
SEQ_CHANNELS = BASE_CHANNELS + ["active_mask", "loss_mask"]
ACTIVE_CFG = {
    "acc_thr_g": 0.02,
    "gyro_thr_dps": 3.0,
    "rel_frac": 0.15,
    "close_sec": 0.05,
    "min_samples": 8,
}


def _load_module(name: str, path: Path):
    """Load a Python file under a private import name.

    Parameters:
        name: Private key used in ``sys.modules``.
        path: Python source file to load.

    Returns:
        The loaded module object.

    Example:
        network = _load_module("kpy_network", Path("kpy/imu_model.py"))
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load KPY module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _active_mask(sequence: np.ndarray) -> np.ndarray:
    """Recreate the motion mask used by the feature extraction pipeline.

    Parameters:
        sequence: ``(400, 20)`` base sequence in :data:`BASE_CHANNELS` order.

    Returns:
        Boolean ``(400,)`` activity mask. The live input has no padding, so all
        samples are valid and the loss mask is always zero.

    Example:
        active = _active_mask(np.zeros((400, 20), dtype=np.float32))
    """
    acc_mag = sequence[:, BASE_CHANNELS.index("lin_acc_mag")]
    gyro_mag = sequence[:, BASE_CHANNELS.index("gyro_mag")]
    acc_threshold = max(
        ACTIVE_CFG["acc_thr_g"],
        ACTIVE_CFG["rel_frac"] * float(np.percentile(acc_mag, 95)),
    )
    gyro_threshold = max(
        ACTIVE_CFG["gyro_thr_dps"],
        ACTIVE_CFG["rel_frac"] * float(np.percentile(gyro_mag, 95)),
    )
    active = (acc_mag > acc_threshold) | (gyro_mag > gyro_threshold)
    close_samples = int(round(ACTIVE_CFG["close_sec"] * FS))
    active = ndimage.binary_closing(
        active, structure=np.ones(max(1, close_samples), dtype=bool), border_value=0
    )
    if int(active.sum()) < ACTIVE_CFG["min_samples"]:
        active[:] = True
    return active


def _segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return half-open ranges for contiguous true values in a mask.

    Parameters:
        mask: One-dimensional Boolean activity mask.

    Returns:
        List of ``(start, stop)`` sample-index pairs.

    Example:
        _segments(np.array([False, True, True, False]))  # [(1, 3)]
    """
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), stops.tolist()))


def _segment_statistics(
    values: np.ndarray, segments: list[tuple[int, int]], signed: bool = True
) -> dict[str, float]:
    """Calculate the active-segment scalar statistics used by G5.

    Parameters:
        values: One-dimensional signal sampled at 200 Hz.
        segments: Contiguous active ranges from :func:`_segments`.
        signed: Include signed AUC for directional signals.

    Returns:
        Statistics in the same suffix set and names as ``global_scalars.csv``.

    Example:
        result = _segment_statistics(signal, [(0, len(signal))])
    """
    if segments:
        selected = np.concatenate([values[start:stop] for start, stop in segments])
        differences = np.concatenate(
            [np.diff(values[start:stop]) for start, stop in segments]
        )
    else:
        selected = np.array([0.0])
        differences = np.array([0.0])
    if not differences.size:
        differences = np.array([0.0])

    skew = float(stats.skew(selected))
    kurtosis = float(stats.kurtosis(selected))
    features = {
        "mean": float(np.mean(selected)),
        "std": float(np.std(selected)),
        "range": float(np.ptp(selected)),
        "iqr": float(np.percentile(selected, 75) - np.percentile(selected, 25)),
        "skew": skew,
        "kurt": kurtosis,
        "rms": float(np.sqrt(np.mean(selected ** 2))),
        "absauc": float(np.sum(np.abs(selected)) / FS),
        "absmax": float(np.max(np.abs(selected))),
        "drms": float(np.sqrt(np.mean(differences ** 2))),
        "dmad": float(np.mean(np.abs(differences))),
        "dmax": float(np.max(np.abs(differences))),
    }
    if signed:
        features["auc"] = float(np.sum(selected) / FS)
    return {key: float(np.nan_to_num(value)) for key, value in features.items()}


def _global_feature_map(sequence: np.ndarray, active: np.ndarray) -> dict[str, float]:
    """Build G5's selected statistics and four-stage feature map.

    Parameters:
        sequence: ``(400, 20)`` base sequence in :data:`BASE_CHANNELS` order.
        active: Boolean activity mask for the active-only scalar statistics.

    Returns:
        Mapping from fully-qualified checkpoint feature names to scalar values.

    Example:
        values = _global_feature_map(np.zeros((400, 20)), np.ones(400, bool))
    """
    segments = _segments(active)
    values: dict[str, float] = {}
    scalar_signals = {
        **{f"lin_{axis}": sequence[:, BASE_CHANNELS.index(f"lin_acc_{axis}")] for axis in "xyz"},
        **{f"gyro_{axis}": sequence[:, BASE_CHANNELS.index(f"gyro_{axis}")] for axis in "xyz"},
        "am": sequence[:, BASE_CHANNELS.index("lin_acc_mag")],
        "wm": sequence[:, BASE_CHANNELS.index("gyro_mag")],
        "p": sequence[:, BASE_CHANNELS.index("axis_proj")],
        "jm": sequence[:, BASE_CHANNELS.index("jerk_mag")],
        "dm": sequence[:, BASE_CHANNELS.index("gyro_rate_mag")],
    }
    for name, signal in scalar_signals.items():
        signed = name.startswith(("lin_", "gyro_")) or name == "p"
        for suffix, value in _segment_statistics(signal, segments, signed).items():
            values[f"global_scalars::{name}_{suffix}"] = value

    angle = sequence[:, [BASE_CHANNELS.index(f"angle_rel_{axis}") for axis in "xyz"]]
    stage_signals = {name: scalar_signals[name] for name in ("am", "wm", "p", "jm", "dm")}
    edges = np.linspace(0, len(sequence), 5).astype(int)
    previous_angle = np.zeros(3, dtype=np.float64)
    for stage_index, (start, stop) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        for name, signal in stage_signals.items():
            stage_values = signal[start:stop]
            values[f"global_stage4::stage{stage_index}_rms_{name}"] = float(
                np.sqrt(np.mean(stage_values ** 2))
            )
            values[f"global_stage4::stage{stage_index}_auc_{name}"] = float(
                np.sum(stage_values) / FS
            )
        current_angle = angle[stop - 1] if stop > start else previous_angle
        for axis_index, axis in enumerate("xyz"):
            values[f"global_stage4::stage{stage_index}_dang_{axis}"] = float(
                current_angle[axis_index] - previous_angle[axis_index]
            )
        previous_angle = current_angle
        projection = scalar_signals["p"][start:stop]
        values[f"global_stage4::stage{stage_index}_p_posmax"] = float(np.max(projection))
        values[f"global_stage4::stage{stage_index}_p_negmin"] = float(np.min(projection))
    return values


class Adapter:
    """Serve one KPY G2 or G5 checkpoint through the shared model contract."""

    def __init__(self, spec: dict, root: Path):
        """Load KPY weights and their checkpoint-specific feature normalizers.

        Parameters:
            spec: ``models.json`` entry with a checkpoint path relative to root.
            root: The ``cyber-demo`` directory.

        Returns:
            None. The model, class order, and normalizers are retained on self.

        Example:
            adapter = Adapter({"path": "g2g5_epoch_aug/groups/G2/seed42/best_model.pt"}, ROOT)
        """
        import torch

        checkpoint_path = Path(root) / spec["path"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        expected_channels = list(checkpoint["sequence_channels"])
        if expected_channels != SEQ_CHANNELS:
            raise ValueError(f"Unsupported KPY sequence channel contract: {expected_channels}")

        model_path = Path(root) / "kpy/resnet1d_features_v2_project/imu_model.py"
        model_module = _load_module("kpy_resnet1d_model", model_path)
        self._torch = torch
        self._model = model_module.ResNet1D(
            in_channels=int(checkpoint["in_channels"]),
            global_dim=int(checkpoint["global_dim"]),
            num_classes=len(checkpoint["classes"]),
            width=int(checkpoint["width"]),
            dropout=float(checkpoint["dropout"]),
        )
        self._model.load_state_dict(checkpoint["model_state_dict"])
        self._model.eval()
        self._sequence_names = expected_channels
        self._global_names = list(checkpoint["global_features"])
        if self._global_names == ["__none__"]:
            self._global_names = []
        self._global_dim = int(checkpoint["global_dim"])
        self._seq_mean = np.asarray(checkpoint["seq_mean"], dtype=np.float32).reshape(1, -1, 1)
        self._seq_std = np.asarray(checkpoint["seq_std"], dtype=np.float32).reshape(1, -1, 1)
        self._global_mean = np.asarray(checkpoint["global_mean"], dtype=np.float32).reshape(1, -1)
        self._global_std = np.asarray(checkpoint["global_std"], dtype=np.float32).reshape(1, -1)
        classes = [int(value) for value in checkpoint["classes"]]
        if any(value < 1 or value > len(LABELS) for value in classes):
            raise ValueError(f"Unsupported KPY MovementId classes: {classes}")
        self.labels = [LABELS[value - 1] for value in classes]

    def predict_proba(self, samples: np.ndarray) -> np.ndarray:
        """Predict a gesture distribution from one raw 400-by-6 window.

        Parameters:
            samples: ``(400, 6)`` linear acceleration in ``m/s^2`` followed by
                angular velocity in ``rad/s``; gravity is already removed.

        Returns:
            Finite softmax probabilities in the checkpoint's MovementId order.

        Example:
            probabilities = adapter.predict_proba(np.zeros((400, 6)))
        """
        window = np.asarray(samples, dtype=np.float32)
        if window.shape != (400, 6):
            raise ValueError(f"Expected input shape (400, 6), got {window.shape}")
        if not np.isfinite(window).all():
            raise ValueError("KPY input window must contain only finite values")

        base_sequence = base_sequence_from_window(window)
        active = _active_mask(base_sequence)
        sequence = np.column_stack((base_sequence, active, np.zeros(400, dtype=np.float32)))
        if self._global_names:
            feature_map = _global_feature_map(base_sequence, active)
            missing = [name for name in self._global_names if name not in feature_map]
            if missing:
                raise ValueError(f"KPY checkpoint requests unsupported global features: {missing[:5]}")
            global_features = np.asarray(
                [feature_map[name] for name in self._global_names], dtype=np.float32
            )[None, :]
        else:
            global_features = np.zeros((1, self._global_dim), dtype=np.float32)

        sequence = sequence.T[None, :, :].astype(np.float32)
        sequence = np.clip((sequence - self._seq_mean) / self._seq_std, -10.0, 10.0)
        global_features = np.clip(
            (global_features - self._global_mean) / self._global_std, -10.0, 10.0
        ).astype(np.float32)
        with self._torch.inference_mode():
            logits = self._model(
                self._torch.from_numpy(sequence),
                self._torch.from_numpy(global_features),
            )
            probabilities = self._torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probabilities.astype(np.float64)