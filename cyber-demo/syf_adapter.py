"""Adapter for syf's MiniRocket bundle driven by a raw 400x6 live window."""
import importlib.util
import sys

import numpy as np

from model_registry import LABELS

_SAMPLE_RATE = 200.0
_CHANNELS = ("lin_acc_x", "lin_acc_z", "lin_acc_mag", "angle_rel_z")


def _load_module(name, path):
    """Import a Python file under a unique module name.

    Parameters:
        name: Name to register in ``sys.modules``.
        path: File to load.

    Returns:
        The imported module.

    Example:
        predict = _load_module("syf_predict", code_dir / "predict.py")
    """
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def signals_from_window(samples):
    """Compute the four physical MiniRocket channels from a live window.

    Parameters:
        samples: ``(T, 6)`` array; linear acceleration in m/s^2 followed by
            angular velocity in rad/s, gravity already removed.

    Returns:
        Dict with ``lin_acc_x``, ``lin_acc_z``, ``lin_acc_mag`` (unit ``g``) and
        ``angle_rel_z`` (degrees, relative to the first sample, obtained by
        integrating gyro z).

    Example:
        signals = signals_from_window(np.zeros((400, 6)))
    """
    window = np.asarray(samples, dtype=np.float32)[:, :6]
    acc_g = window[:, :3] / 9.80665
    gyro_deg = np.rad2deg(window[:, 3:6])
    angle_z = np.cumsum(gyro_deg[:, 2] / _SAMPLE_RATE)
    angle_z -= angle_z[0]
    return {
        "lin_acc_x": acc_g[:, 0],
        "lin_acc_z": acc_g[:, 2],
        "lin_acc_mag": np.linalg.norm(acc_g, axis=1),
        "angle_rel_z": angle_z,
    }


class Adapter:
    """Expose syf's single MiniRocket + Ridge head through ``predict_proba``."""

    def __init__(self, spec, root):
        model_path = root / spec["path"]
        code_dir = model_path.parent.parent / "code"
        # The bundle pickles classes from ``model.py`` and ``predict.py`` imports
        # ``data.py`` by bare name, so the code folder must be importable before
        # unpickling.
        if str(code_dir) not in sys.path:
            sys.path.append(str(code_dir))
        # demo_kpy adds its own ``model/`` folder to sys.path; register the
        # bundle's real modules first so unpickling cannot resolve ``model`` to
        # that namespace package instead.
        for module_name in ("model", "data"):
            if module_name not in sys.modules:
                _load_module(module_name, code_dir / f"{module_name}.py")
        import joblib

        self._predict_helpers = _load_module("syf_predict", code_dir / "predict.py")
        self._bundle = joblib.load(model_path)
        config = self._bundle["config"]
        self._channels = list(config["channels"])
        if not set(self._channels).issubset(_CHANNELS):
            raise ValueError(f"unsupported MiniRocket channels: {self._channels}")
        self._length = int(config["aligned_points"])
        self._normalization = config["normalization"]
        self._model = self._bundle["model"]
        self._classes = [int(c) for c in self._model.classes_]
        self.labels = [LABELS[c - 1] for c in self._classes]

    def predict_proba(self, samples):
        """Classify one live window.

        Parameters:
            samples: ``(T, 6)`` linear acceleration (m/s^2) + angular velocity
                (rad/s).

        Returns:
            Softmax over the Ridge decision scores, ordered like ``self.labels``.

        Example:
            probs = adapter.predict_proba(np.zeros((400, 6)))
        """
        signals = signals_from_window(samples)
        raw = np.stack(
            [signals[name][None, :] for name in self._channels], axis=1
        ).astype(np.float32)
        masks = np.ones((1, raw.shape[2]), dtype=np.float32)
        features = self._predict_helpers.preprocess(
            raw,
            masks,
            masks,
            length=self._length,
            normalization=self._normalization,
        )
        scores = self._decision_scores(features)[0]
        shifted = scores - scores.max()
        weights = np.exp(shifted)
        return weights / weights.sum()

    def _decision_scores(self, features):
        """Return raw Ridge class scores for ``(N, C, L)`` features.

        ``RidgeClassifier`` exposes no ``predict_proba``, so the encoded
        MiniRocket features are pushed through the fitted scaler and linear head
        to recover comparable class scores.

        Parameters:
            features: ``(N, C, L)`` array produced by ``preprocess``.

        Returns:
            ``(N, n_classes)`` decision scores.

        Example:
            scores = adapter._decision_scores(features)
        """
        encoded = self._model.transform(features)
        scaled = self._model.scaler_.transform(encoded)
        classifier = self._model.classifier_
        return scaled @ classifier.coef_.T + classifier.intercept_
