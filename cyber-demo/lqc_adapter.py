"""Adapter for lqc's TCN + LSTM g2 checkpoint driven by a raw 400x6 live window.

The checkpoint expects 20 sequence channels x 400 time steps, rebuilt here from
the same recipe used by ``data_wash/imu_pipeline/sliding_window_features.py``:
linear acceleration in ``g``, angular velocity in ``deg/s``, gyro-bias removal,
relative attitude angles, magnitudes, the principal-axis projection and the
masked jerk / angular-rate derivatives.  Everything is standardised with the
per-channel statistics of the training split before the network runs.

Example:
    predict = Adapter({"path": "lqc/model/work/runs/g2_s42"}, ROOT).predict_proba
    probs = predict(np.zeros((400, 6)))
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

from model_registry import LABELS

FS = 200.0
N_OUT = 400
STATIC_SEC = 0.15
ACTIVE_CFG = {
    "acc_thr_g": 0.02,
    "gyro_thr_dps": 3.0,
    "rel_frac": 0.15,
    "close_sec": 0.05,
    "min_samples": 8,
}
CHANNELS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "gyro_x", "gyro_y", "gyro_z",
    "angle_rel_x", "angle_rel_y", "angle_rel_z",
    "lin_acc_mag", "gyro_mag", "axis_proj",
    "jerk_x", "jerk_y", "jerk_z", "jerk_mag",
    "gyro_rate_x", "gyro_rate_y", "gyro_rate_z", "gyro_rate_mag",
]


def _load_module(name: str, path: Path):
    """Import a Python file under a private module name.

    A private name keeps lqc's ``net`` module from clashing with another
    member's module of the same name inside the shared demo process.

    Parameters:
        name: Name to register in ``sys.modules``.
        path: File to load.

    Returns:
        The imported module.

    Example:
        net = _load_module("lqc_net", model_dir / "net.py")
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _estimate_bias(gyro: np.ndarray, fs: float = FS) -> np.ndarray:
    """Estimate the gyro bias from the quietest slice of one window.

    Training removed a per-recording bias measured on the least-moving
    ``STATIC_SEC`` of every gesture; a live window has no recording context, so
    the same least-moving slice of the window itself is used instead.

    Parameters:
        gyro: ``(N, 3)`` angular velocity in ``deg/s``.
        fs: Sampling rate in Hz.

    Returns:
        ``(3,)`` bias vector in ``deg/s``.

    Example:
        bias = _estimate_bias(np.zeros((400, 3)))
    """
    n = len(gyro)
    k = int(max(5, round(STATIC_SEC * fs)))
    if n <= k:
        return gyro.mean(axis=0)
    moving = np.convolve(np.linalg.norm(gyro, axis=1), np.ones(k) / k, mode="valid")
    start = int(np.argmin(moving))
    return gyro[start:start + k].mean(axis=0)


def _principal_axis(values: np.ndarray, active: np.ndarray):
    """First principal component of the 3-axis acceleration and its sign.

    Parameters:
        values: ``(N, 3)`` linear acceleration in ``g``.
        active: Boolean mask restricting the fit to the motion segment.

    Returns:
        ``(direction, ratio)`` - unit vector flipped so that the largest
        absolute projection is positive, and the numerator of the explained
        variance ratio (unused here but kept for parity with training).

    Example:
        direction, _ = _principal_axis(np.zeros((400, 3)), np.ones(400, bool))
    """
    sel = values[active] if active.sum() >= 3 else values
    if len(sel) < 3:
        return np.array([1.0, 0.0, 0.0]), 0.0
    cov = np.cov(sel - sel.mean(axis=0), rowvar=False)
    eigenvalues, vectors = np.linalg.eigh(np.atleast_2d(cov))
    direction = vectors[:, int(np.argmax(eigenvalues))]
    projection = values @ direction
    ref = projection[active] if active.sum() >= 3 else projection
    peak = int(np.argmax(np.abs(ref)))
    if abs(ref[peak]) > 0 and ref[peak] < 0:
        direction = -direction
    total = float(np.sum(eigenvalues))
    return direction, float(np.max(eigenvalues) / total) if total > 0 else 0.0


def sequence_from_window(samples: np.ndarray, fs: float = FS) -> np.ndarray:
    """Rebuild lqc's 20 sequence channels from a raw live window.

    Mirrors ``build_signals`` in ``sliding_window_features.py``: convert to
    ``g`` / ``deg/s``, remove the gyro bias, integrate the relative angle,
    derive magnitudes, the principal-axis projection and the masked
    jerk / angular-rate derivatives.

    Parameters:
        samples: ``(400, 6)`` array of linear acceleration in ``m/s^2``
            followed by angular velocity in ``rad/s`` (gravity already
            removed by the caller).
        fs: Sampling rate of the window in Hz.

    Returns:
        ``(400, 20)`` float32 array in :data:`CHANNELS` order.

    Example:
        seq = sequence_from_window(np.zeros((400, 6)))
        seq.shape                       # (400, 20)
    """
    window = np.asarray(samples, dtype=np.float64)[:, :6]
    lin = window[:, :3] / 9.80665  # m/s^2 -> g
    gyro = np.rad2deg(window[:, 3:6])  # rad/s -> deg/s
    gyro = gyro - _estimate_bias(gyro, fs)

    ang_rel = np.cumsum(gyro / fs, axis=0)
    ang_rel -= ang_rel[0]

    acc_mag = np.linalg.norm(lin, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    thr_a = max(ACTIVE_CFG["acc_thr_g"], ACTIVE_CFG["rel_frac"] * float(np.percentile(acc_mag, 95)))
    thr_w = max(ACTIVE_CFG["gyro_thr_dps"], ACTIVE_CFG["rel_frac"] * float(np.percentile(gyro_mag, 95)))
    motion = (acc_mag > thr_a) | (gyro_mag > thr_w)
    if ACTIVE_CFG["close_sec"] > 0:
        k = int(max(1, round(ACTIVE_CFG["close_sec"] * fs)))
        motion = ndimage.binary_closing(motion, structure=np.ones(k, bool), border_value=0)
    active = motion.copy()
    if active.sum() < ACTIVE_CFG["min_samples"]:
        active[:] = True

    dt = 1.0 / float(fs)
    jerk = np.gradient(lin, dt, axis=0)
    gyro_rate = np.gradient(gyro, dt, axis=0)
    jerk[~active] = 0.0
    gyro_rate[~active] = 0.0

    axis_dir, _ratio = _principal_axis(lin, active)
    projection = lin @ axis_dir

    return np.stack(
        [
            lin[:, 0], lin[:, 1], lin[:, 2],
            gyro[:, 0], gyro[:, 1], gyro[:, 2],
            ang_rel[:, 0], ang_rel[:, 1], ang_rel[:, 2],
            acc_mag, gyro_mag, projection,
            jerk[:, 0], jerk[:, 1], jerk[:, 2], np.linalg.norm(jerk, axis=1),
            gyro_rate[:, 0], gyro_rate[:, 1], gyro_rate[:, 2],
            np.linalg.norm(gyro_rate, axis=1),
        ],
        axis=1,
    ).astype(np.float32)


class Adapter:
    """Expose lqc's g2 TCN + LSTM checkpoint through ``predict_proba``."""

    def __init__(self, spec, root):
        """Load the checkpoint, its network code and the training statistics.

        Parameters:
            spec: Entry of ``models.json``; ``spec["path"]`` points at the run
                directory (relative to ``root``). Optional ``code_dir`` and
                ``norm_path`` override the network source and normalizer paths.
            root: The ``cyber-demo`` directory.

        Example:
            adapter = Adapter(spec, ROOT)
        """
        import torch

        run_dir = Path(root) / spec["path"]
        model_dir = Path(root) / spec["code_dir"] if "code_dir" in spec else run_dir.parents[2]
        net = _load_module("lqc_net", model_dir / "net.py")

        checkpoint = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if list(config["seq_channels"]) != CHANNELS:
            raise ValueError("lqc checkpoint channels do not match the adapter recipe")
        if int(config["n_global"]) != 0:
            raise ValueError("lqc adapter supports the sequence-only g2 checkpoint")

        self._torch = torch
        self._model = net.GestureNet(
            int(config["n_seq_channels"]),
            int(config["n_global"]),
            hidden=int(config["hidden"]),
            dropout=float(config["dropout"]),
        )
        self._model.load_state_dict(checkpoint["state_dict"])
        self._model.eval()

        stats_path = Path(root) / spec["norm_path"] if "norm_path" in spec else run_dir / "norm_stats.npz"
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"missing {stats_path}; generate it with "
                f"`python lqc_adapter.py --write-norm --cache <features.npz> --out {stats_path}`"
            )
        with np.load(stats_path) as stats:
            if list(stats["channels"]) != CHANNELS:
                raise ValueError("normalisation statistics were built for other channels")
            self._mean = stats["seq_mean"].astype(np.float32)
            self._std = stats["seq_std"].astype(np.float32)
        self.labels = list(LABELS)

    def predict_proba(self, samples: np.ndarray) -> np.ndarray:
        """Classify one live window.

        Parameters:
            samples: ``(T, 6)`` linear acceleration (m/s^2) + angular velocity
                (rad/s).

        Returns:
            Softmax over the ten MovementIds, ordered like ``self.labels``
            (``labels[i]`` is MovementId ``i + 1``) and summing to 1.

        Example:
            probs = adapter.predict_proba(np.zeros((400, 6)))
        """
        sequence = sequence_from_window(samples)
        scaled = (sequence - self._mean[None, :]) / self._std[None, :]
        # The network consumes channel-major (1, 20, 400) waveforms.
        seq_t = self._torch.from_numpy(scaled.T[None].astype(np.float32))
        valid = self._torch.ones((1, sequence.shape[0]), dtype=self._torch.bool)
        glob = self._torch.zeros((1, 0), dtype=self._torch.float32)
        with self._torch.inference_mode():
            logits = self._model(seq_t, valid, glob)
            probs = self._torch.softmax(logits, dim=1).numpy()[0]
        return probs.astype(np.float64)


def _split_indices(labels: np.ndarray, seed: int, train_frac: float = 0.80,
                   val_frac: float = 0.15):
    """Reproduce ``data.stratified_split`` so the training slice is identical.

    Parameters:
        labels: ``(N,)`` MovementId labels.
        seed: Split seed stored in the checkpoint config.
        train_frac: Share of all rows used for train + validation.
        val_frac: Share of all rows used for validation.

    Returns:
        Sorted training-row indices.

    Example:
        train_index = _split_indices(labels, 42)
    """
    from sklearn.model_selection import train_test_split

    index = np.arange(len(labels))
    rest, _test = train_test_split(index, test_size=1.0 - train_frac,
                                   random_state=seed, stratify=labels)
    train, _val = train_test_split(rest, test_size=val_frac / train_frac,
                                   random_state=seed, stratify=labels[rest])
    return np.sort(train)


def write_norm_stats(cache_path: Path, out_path: Path, seed: int = 42) -> Path:
    """Fit the per-channel normaliser and save it next to the checkpoint.

    Parameters:
        cache_path: ``work/cache/features.npz`` of the lqc training run.
        out_path: Destination ``norm_stats.npz`` inside the run directory.
        seed: Split seed (the g2 run stores 42).

    Returns:
        The written path.

    Example:
        write_norm_stats(Path("lqc/model/work/cache/features.npz"),
                         Path("lqc/model/work/runs/g2_s42/norm_stats.npz"))
    """
    with np.load(cache_path) as cache:
        seq, valid, labels = cache["seq"], cache["valid"], cache["labels"]
    train_index = _split_indices(labels, seed)

    weights = valid[train_index].astype(np.float64)[:, None, :]
    count = np.maximum(weights.sum(axis=(0, 2)), 1.0)
    mean = (seq[train_index] * weights).sum(axis=(0, 2)) / count
    centred = seq[train_index] - mean[None, :, None]
    std = np.sqrt(((centred ** 2) * weights).sum(axis=(0, 2)) / count) + 1e-6

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        seq_mean=mean.astype(np.float32),
        seq_std=std.astype(np.float32),
        channels=np.asarray(CHANNELS),
        seed=np.int64(seed),
        train_rows=np.int64(len(train_index)),
    )
    return out_path


def main() -> None:
    """Command line entry that regenerates ``norm_stats.npz`` for the adapter.

    Example:
        python lqc_adapter.py --write-norm \
            --cache ../../lqc/model/work/cache/features.npz \
            --out ../../lqc/model/work/runs/g2_s42/norm_stats.npz
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-norm", action="store_true")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    path = write_norm_stats(args.cache, args.out, args.seed)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
