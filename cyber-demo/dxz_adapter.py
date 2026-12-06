"""Adapter for dxz's MoE checkpoints (11-channel sequence built from a raw window)."""
import importlib.util

import numpy as np

from model_registry import LABELS


def _load_infer_module(root):
    """Load dxz's standalone ``infer.py`` without touching ``sys.path``.

    Parameters:
        root: The ``cyber-demo`` directory that contains the member folders.

    Returns:
        The imported ``dxz/infer.py`` module.

    Example:
        infer = _load_infer_module(ROOT)
        classifier = infer.GestureClassifier(ROOT / "dxz/moe_seqonly_best.pth")
    """
    path = root / "dxz" / "infer.py"
    spec = importlib.util.spec_from_file_location("dxz_infer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sequence_from_window(samples, fs=200.0):
    """Rebuild dxz's 11 sequence channels from an already sampled window.

    Mirrors ``infer.sequence_from_raw`` on a 200 Hz grid: linear acceleration is
    converted to ``g``, gyro to ``deg/s``, and the derived magnitude / axis
    projection / jerk / gyro-rate channels are appended.

    Parameters:
        samples: ``(400, 6)`` array of linear acceleration (m/s^2) and angular
            velocity (rad/s), with gravity already removed.
        fs: Sampling rate of the window in Hz.

    Returns:
        ``(400, 11)`` float32 array.

    Example:
        seq = sequence_from_window(np.zeros((400, 6)))
    """
    window = np.asarray(samples, dtype=np.float64)[:, :6]
    lin = window[:, :3] / 9.80665                      # m/s^2 -> g
    lin -= lin.mean(axis=0, keepdims=True)             # same global centering
    gyro = np.rad2deg(window[:, 3:6])                  # rad/s -> deg/s
    acc_mag = np.linalg.norm(lin, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)
    dt = 1.0 / float(fs)
    jerk_mag = np.linalg.norm(np.gradient(lin, dt, axis=0), axis=1)
    rate_mag = np.linalg.norm(np.gradient(gyro, dt, axis=0), axis=1)

    active = (acc_mag > max(0.02, 0.15 * np.percentile(acc_mag, 95))) | (
        gyro_mag > max(3.0, 0.15 * np.percentile(gyro_mag, 95))
    )
    if active.sum() < 8:
        active[:] = True
    centered = lin - lin[active].mean(axis=0)
    axis = np.linalg.svd(centered[active], full_matrices=False)[2][0]
    projection = centered @ axis
    if projection[np.argmax(np.abs(projection))] < 0:
        projection = -projection

    return np.stack(
        [lin[:, 0], lin[:, 1], lin[:, 2],
         gyro[:, 0], gyro[:, 1], gyro[:, 2],
         acc_mag, gyro_mag, projection, jerk_mag, rate_mag],
        axis=1,
    ).astype(np.float32)


class Adapter:
    """Expose one dxz MoE checkpoint through ``predict_proba``."""

    def __init__(self, spec, root):
        self.model = _load_infer_module(root).GestureClassifier(
            root / spec["path"], device="cpu"
        )
        class_ids = [int(i) for i in self.model.class_ids]
        if sorted(class_ids) != list(range(1, 11)):
            raise ValueError("dxz adapter expects MovementId classes 1..10")
        self.labels = [LABELS[i - 1] for i in class_ids]
        # ``predict_features`` returns probabilities aligned with ``classes``.
        self._classes = list(self.model.classes)

    def predict_proba(self, samples):
        """Classify one live window.

        Parameters:
            samples: ``(400, 6)`` linear acceleration (m/s^2) + angular velocity
                (rad/s).

        Returns:
            Probability vector ordered like ``self._classes`` (sums to 1).
            For checkpoints that need the 382 window-level features this call
            passes ``None``; dxz's own API then falls back to a zero vector and
            flags the result as degraded.

        Example:
            probs = adapter.predict_proba(np.zeros((400, 6)))
        """
        sequence = sequence_from_window(samples)
        result = self.model.predict_features(sequence, None, topk=len(self._classes))
        scores = {item["label"]: item["proba"] for item in result["topk"]}
        return np.asarray([scores[name] for name in self._classes], dtype=np.float64)
