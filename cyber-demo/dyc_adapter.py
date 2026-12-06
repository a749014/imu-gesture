"""Adapter for dyc's four-checkpoint ensemble on a raw 400x6 live window."""
from importlib import import_module
import importlib.util
import sys

import numpy as np

from model_registry import LABELS

_PACKAGE_ALIAS = "dyc_imu_gesture"


def _load_engine_class(root):
    """Import dyc's ``imu_gesture`` package under a private alias.

    dyc ships its own ``imu_gesture`` package, while the demo already imported
    the root copy. Registering dyc's version as ``dyc_imu_gesture`` lets both
    coexist in one process.

    Parameters:
        root: The ``cyber-demo`` directory that contains the member folders.

    Returns:
        ``dyc_imu_gesture.engine.RecognitionEngine``.

    Example:
        Engine = _load_engine_class(ROOT)
    """
    if _PACKAGE_ALIAS not in sys.modules:
        package_dir = root / "dyc" / "imu_gesture"
        spec = importlib.util.spec_from_file_location(
            _PACKAGE_ALIAS,
            package_dir / "__init__.py",
            submodule_search_locations=[str(package_dir)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[_PACKAGE_ALIAS] = module
        spec.loader.exec_module(module)
    return import_module(f"{_PACKAGE_ALIAS}.engine").RecognitionEngine


class Adapter:
    """Expose dyc's probability-averaged ensemble through ``predict_proba``."""

    def __init__(self, spec, root):
        engine_class = _load_engine_class(root)
        paths = spec["path"]
        runs = [root / path for path in (paths if isinstance(paths, list) else [paths])]
        # gravity=False: live samples are already gravity-free linear acceleration.
        self.engine = engine_class(runs, gravity=False)
        self.labels = [gesture.label for gesture in self.engine.cfg.gestures]
        if not set(self.labels).issubset(LABELS):
            raise ValueError("dyc labels are not part of the shared label set")

    def predict_proba(self, samples):
        """Classify one live window.

        Parameters:
            samples: ``(T, 6)`` linear acceleration (m/s^2) + angular velocity
                (rad/s). The 9-channel heads receive a gyro-integrated relative
                angle as their third block.

        Returns:
            Averaged probability vector ordered like ``self.labels``.

        Example:
            probs = adapter.predict_proba(np.zeros((400, 6)))
        """
        window = np.asarray(samples, dtype=np.float32)
        if window.ndim != 2 or window.shape[1] < 6:
            raise ValueError("dyc adapter expects a (T, 6) window")
        return np.asarray(self.engine.classify(window), dtype=np.float64)
