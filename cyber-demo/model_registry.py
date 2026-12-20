"""Adapters accept 400x6 linear acceleration / rad/s and return probabilities."""
import importlib
import json
from pathlib import Path
from threading import RLock
import numpy as np
from imu_gesture.engine import RecognitionEngine

ROOT = Path(__file__).resolve().parent
LABELS = ['向上滑','向下滑','顺时针画圈','逆时针画圈','双击','单击','向左滑','向右滑','连续左右滑','无动作']


class Registry:
    def __init__(self, config=None):
        self.config = config or json.loads((ROOT / 'models.json').read_text(encoding='utf-8-sig'))
        self.default = self.config['default']
        self.cache = {}
        # Adapter / engine instances kept next to the predict closures so the
        # demo server can post-process them (e.g. torch.compile swapping).
        self.adapters = {}
        self.lock = RLock()

    def load(self, model_id):
        with self.lock:
            if model_id in self.cache:
                return self.cache[model_id]
            spec = self.config['models'][model_id]
            if spec['adapter'] == 'checkpoint':
                model = RecognitionEngine(ROOT / spec['path'])
                if model.window != 400 or model.fs != 200 or model.gravity:
                    raise ValueError('Checkpoint must accept 400 samples at 200 Hz with no internal gravity removal')
                names = [g.label for g in model.cfg.gestures]
                classify = model.classify
            else:
                module, factory = spec['adapter'].split(':', 1)
                model = getattr(importlib.import_module(module), factory)(spec, ROOT)
                names = list(model.labels)
                classify = model.predict_proba
            if len(names) != len(set(names)) or not set(names).issubset(LABELS) or len(names) < 2:
                raise ValueError('Adapter labels must be unique supported Chinese gesture names')
            def predict(samples):
                with self.lock:
                    probabilities = np.asarray(classify(samples), dtype=np.float64)
                if probabilities.shape != (len(names),) or not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1, atol=1e-4):
                    raise ValueError('Adapter must return a finite normalized probability vector')
                result = np.zeros(len(LABELS))
                for name, probability in zip(names, probabilities):
                    result[LABELS.index(name)] = probability
                return result
            predict(np.zeros((400, 6), dtype=np.float32))
            self.cache[model_id] = predict
            self.adapters[model_id] = model
            return predict

    def get_adapter(self, model_id):
        """Return the adapter instance behind ``load(model_id)``.

        Parameters:
            model_id: Key in ``models.json``.

        Returns:
            The adapter object (``Adapter`` or checkpoint ``RecognitionEngine``).

        Example:
            adapter = registry.get_adapter('asdeep_fusion')
        """
        self.load(model_id)
        with self.lock:
            return self.adapters.get(model_id)

    def info(self, model_id):
        spec = self.config['models'][model_id]
        return dict(id=model_id, name=spec.get('name',model_id), version=model_id,
                    labels=LABELS, threshold=0.65, window=400, fs=200)

registry = Registry()
