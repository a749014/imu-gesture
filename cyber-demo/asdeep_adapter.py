"""Adapter for asdeep's late-fusion IMUNet checkpoint on a raw 400x6 window."""
from importlib import import_module
import importlib.util
import sys

import numpy as np

from model_registry import LABELS

_PACKAGE_ALIAS = "asdeep_imu_gesture"


def _load_engine_class(root):
    """Import asdeep's ``imu_gesture`` package under a private alias.

    The demo process already imports the root ``imu_gesture`` package (an older
    copy without the fusion model). Loading asdeep's copy under the same name
    would shadow it, so it is registered under ``asdeep_imu_gesture`` instead.

    Parameters:
        root: The ``cyber-demo`` directory that contains the member folders.

    Returns:
        ``asdeep_imu_gesture.engine.RecognitionEngine``.

    Example:
        Engine = _load_engine_class(ROOT)
        engine = Engine(ROOT / "asdeep/imu-gesture/runs/features-20261122-113627")
    """
    if _PACKAGE_ALIAS not in sys.modules:
        package_dir = root / "asdeep" / "imu-gesture" / "imu_gesture"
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
    """Expose asdeep's fusion model through the registry's ``predict_proba`` API."""

    def __init__(self, spec, root):
        engine_class = _load_engine_class(root)
        # gravity=False: the live pipeline already removed gravity before
        # handing us linear acceleration in m/s^2.
        self.engine = engine_class(root / spec["path"], gravity=False)
        self.labels = [gesture.label for gesture in self.engine.cfg.gestures]
        if not set(self.labels).issubset(LABELS):
            raise ValueError("asdeep labels are not part of the shared label set")

    def predict_proba(self, samples):
        """Classify one live window.

        Parameters:
            samples: ``(T, 6)`` array; the first three columns are linear
                acceleration in m/s^2, the last three angular velocity in rad/s.

        Returns:
            Probability vector ordered like ``self.labels`` (sums to 1).

        Example:
            probs = adapter.predict_proba(np.zeros((400, 6)))
        """
        window = np.asarray(samples, dtype=np.float32)
        if window.ndim != 2 or window.shape[1] < 6:
            raise ValueError("asdeep adapter expects a (T, 6) window")
        # classify() also converts m/s^2 -> g and rad/s -> deg/s internally.
        return np.asarray(self.engine.classify(window), dtype=np.float64)
