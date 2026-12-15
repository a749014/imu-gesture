"""Head-only fine-tuning for syf's MiniRocket + Ridge bundle."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np

import syf_adapter

from ..contracts import InputBuildError
from ..options import FinetuneOptions
from ..source import WindowSource
from ..trainer import TrainConfig, classification_metrics, stratified_split


class MiniRocketFineTuner:
    """Refit the standardiser and Ridge head on frozen MiniRocket features.

    The random convolution kernels (``model.parameters_``) are never changed:
    the backbone is the MiniRocket transform, and only ``scaler_`` /
    ``classifier_`` are replaced.

    Example:
        tuner = MiniRocketFineTuner("syf_minirocket", spec, ROOT, entry, options)
        inputs, mode = tuner.build_inputs(source, "parity")
    """

    def __init__(
        self,
        model_id: str,
        spec: dict,
        root: str | Path,
        entry: dict,
        options: FinetuneOptions,
    ) -> None:
        """Load the joblib bundle and prepare the module imports.

        Parameters:
            model_id: Registry id.
            spec: Entry from ``models.json``.
            root: The ``cyber-demo`` directory.
            entry: Entry from ``finetune_registry.json``.
            options: Per-run switches (``syf_alpha`` is used here).
        """
        self.model_id = model_id
        self.spec = spec
        self.root = Path(root)
        self.entry = entry
        self.options = options
        self.model_path = self.root / spec["path"]
        self.code_dir = self.model_path.parent.parent / "code"
        if str(self.code_dir) not in sys.path:
            sys.path.append(str(self.code_dir))
        for module_name in ("model", "data"):
            if module_name not in sys.modules:
                syf_adapter._load_module(module_name, self.code_dir / f"{module_name}.py")
        self.predict = syf_adapter._load_module(
            "syf_predict", self.code_dir / "predict.py"
        )
        self.bundle = joblib.load(self.model_path)
        self.model = self.bundle["model"]
        self.config = self.bundle["config"]
        self.channels = list(self.config["channels"])
        self.length = int(self.config["aligned_points"])
        self.normalization = str(self.config["normalization"])
        self.mid_to_index = {
            int(class_id): index for index, class_id in enumerate(self.model.classes_)
        }

    # ------------------------------------------------------------------ #
    # Input building
    # ------------------------------------------------------------------ #
    def build_inputs(self, source: WindowSource, mode: str) -> tuple[dict[str, Any], str]:
        """Build MiniRocket features ``(N, 9996)`` from the frozen transform.

        Parameters:
            source: Model-agnostic windows.
            mode: ``"parity"`` (adapter recipes) or ``"direct"`` (feature
                tables).

        Returns:
            ``({"Z", "labels"}, mode)``.

        Example:
            inputs, mode = tuner.build_inputs(source, "parity")
        """
        if mode == "parity":
            return self._build_parity(source), "parity"
        if mode == "direct":
            return self._build_direct(source), "direct"
        raise ValueError(f"unknown input mode: {mode}")

    def _labels(self, source: WindowSource) -> np.ndarray:
        """Validate and return ``MovementId`` labels (1..10).

        RidgeClassifier predicts class labels directly, so unlike the torch
        models these targets must stay as MovementIds rather than 0-based
        indices.

        Example:
            y = tuner._labels(source)           # array([1, 2, ...])
        """
        labels = []
        for mid in source.labels:
            mid = int(mid)
            if mid not in self.mid_to_index:
                raise InputBuildError(f"MovementId {mid} is not a syf class")
            labels.append(mid)
        return np.asarray(labels, dtype=np.int64)

    def _metrics(
        self, truth_mid: np.ndarray, pred_mid: np.ndarray
    ) -> dict[str, Any]:
        """Score MovementId predictions with zero-based class indices.

        Parameters:
            truth_mid: Ground-truth MovementIds.
            pred_mid: Predicted MovementIds.

        Returns:
            Accuracy, macro-F1 and per-class recall.

        Example:
            metrics = tuner._metrics(np.array([1, 2]), np.array([1, 1]))
        """
        truth = np.asarray(
            [self.mid_to_index[int(mid)] for mid in truth_mid], dtype=np.int64
        )
        pred = np.asarray(
            [self.mid_to_index.get(int(mid), -1) for mid in pred_mid], dtype=np.int64
        )
        return classification_metrics(truth, pred, n_classes=len(self.mid_to_index))

    def _build_parity(self, source: WindowSource) -> dict[str, Any]:
        """Use ``signals_from_window`` exactly like the live adapter.

        Example:
            inputs = tuner._build_parity(source)
        """
        raw = np.stack(
            [
                np.stack(
                    [
                        syf_adapter.signals_from_window(source.raw[index])[name]
                        for name in self.channels
                    ],
                    axis=0,
                )
                for index in range(len(source))
            ],
            axis=0,
        )
        return self._encode(raw, source)

    def _build_direct(self, source: WindowSource) -> dict[str, Any]:
        """Read the four physical channels directly from the feature tables.

        Example:
            inputs = tuner._build_direct(source)
        """
        missing = [name for name in self.channels if name not in source.channels]
        if missing:
            raise InputBuildError(f"missing syf channels: {missing}")
        raw = np.stack(
            [source.channels[name] for name in self.channels], axis=1
        ).astype(np.float32)
        return self._encode(raw, source)

    def _encode(self, raw: np.ndarray, source: WindowSource) -> dict[str, Any]:
        """Run the shared preprocess + MiniRocket transform.

        Parameters:
            raw: ``(N, 4, 400)`` physical signals.
            source: Source providing the active/loss masks.

        Returns:
            ``{"Z": (N, 9996), "labels": (N,)}``.

        Example:
            data = tuner._encode(raw, source)
        """
        features = self.predict.preprocess(
            raw,
            source.masks["active"],
            source.masks["loss"],
            length=self.length,
            normalization=self.normalization,
        )
        return {"Z": self.model.transform(features), "labels": self._labels(source)}

    # ------------------------------------------------------------------ #
    # Training and saving
    # ------------------------------------------------------------------ #
    def evaluate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the current MiniRocket + Ridge bundle on an input dict.

        Parameters:
            inputs: Output of :meth:`build_inputs` for any source.

        Returns:
            Accuracy, macro-F1 and per-class recall.

        Example:
            metrics = tuner.evaluate(control_inputs)
        """
        predictions = self.model.classifier_.predict(
            self.model.scaler_.transform(inputs["Z"])
        )
        return self._metrics(inputs["labels"], predictions)

    def fit(
        self,
        inputs: dict[str, Any],
        config: TrainConfig,
        control_inputs: dict[str, Any] | None = None,
        control_baseline: dict[str, Any] | None = None,
        control_max_drop: float = 0.02,
    ) -> dict[str, Any]:
        """Fit ``StandardScaler`` and ``RidgeClassifier`` on the frozen features.

        Parameters:
            inputs: Output of :meth:`build_inputs`.
            config: Training hyper-parameters (``val_ratio``, ``seed`` and
                ``class_weight`` are used; ``epochs``/``lr`` do not apply).
            control_inputs: Optional original-user inputs for evaluation only.
            control_baseline: Metrics of the original bundle on the control set.
            control_max_drop: Maximum allowed control macro-F1 drop.

        Returns:
            Result dict with the fitted scaler, classifier and metrics.

        Example:
            result = tuner.fit(inputs, TrainConfig())
        """
        from sklearn.linear_model import RidgeClassifier
        from sklearn.preprocessing import StandardScaler

        labels = inputs["labels"]
        encoded = inputs["Z"]
        original_scaler = self.model.scaler_
        original_classifier = self.model.classifier_
        train_idx, val_idx = stratified_split(labels, config.val_ratio, config.seed)
        scaler = StandardScaler(with_mean=False).fit(encoded[train_idx])
        class_weight = None if config.class_weight == "none" else "balanced"
        classifier = RidgeClassifier(
            alpha=float(self.options.syf_alpha), class_weight=class_weight
        ).fit(scaler.transform(encoded[train_idx]), labels[train_idx])

        def metrics_with(
            use_scaler: Any, use_classifier: Any, data: dict[str, Any]
        ) -> dict[str, Any]:
            """Score one scaler/classifier pair on ``Z`` features."""
            predictions = use_classifier.predict(use_scaler.transform(data["Z"]))
            return self._metrics(data["labels"], predictions)

        if len(val_idx):
            new_user_before = metrics_with(
                original_scaler, original_classifier,
                {"Z": encoded[val_idx], "labels": labels[val_idx]},
            )
        else:
            new_user_before = metrics_with(
                original_scaler, original_classifier,
                {"Z": encoded[train_idx], "labels": labels[train_idx]},
            )

        train_metrics = metrics_with(
            scaler, classifier,
            {"Z": encoded[train_idx], "labels": labels[train_idx]},
        )
        if len(val_idx):
            metrics = metrics_with(
                scaler, classifier,
                {"Z": encoded[val_idx], "labels": labels[val_idx]},
            )
        else:
            metrics = dict(train_metrics)

        control = None
        not_updated = False
        if control_inputs is not None:
            before = control_baseline or {}
            after = metrics_with(scaler, classifier, control_inputs)
            constraint_ok = True
            if before:
                constraint_ok = (
                    after["macro_f1"] >= before["macro_f1"] - control_max_drop
                )
            if not constraint_ok:
                # Keep the original head so the original user cannot regress.
                scaler, classifier = original_scaler, original_classifier
                not_updated = True
                train_metrics = metrics_with(
                    scaler, classifier,
                    {"Z": encoded[train_idx], "labels": labels[train_idx]},
                )
                if len(val_idx):
                    metrics = metrics_with(
                        scaler, classifier,
                        {"Z": encoded[val_idx], "labels": labels[val_idx]},
                    )
                else:
                    metrics = dict(train_metrics)
            delta = {
                key: float(after[key] - before[key])
                for key in ("accuracy", "macro_f1")
                if key in before
            }
            control = {
                "before": before,
                "after": after,
                "delta": delta,
                "max_drop": float(control_max_drop),
                "constraint_ok": bool(constraint_ok),
                "rejected_epochs": 0 if constraint_ok else 1,
            }
        return {
            "scaler": scaler,
            "classifier": classifier,
            "metrics": metrics,
            "new_user_before": new_user_before,
            "train_metrics": train_metrics,
            "split": {"train": train_idx, "val": val_idx},
            "control": control,
            "not_updated": not_updated,
        }

    def weight_files(self) -> list[Path]:
        """Return the joblib bundle path.

        Example:
            tuner.weight_files()                # [minirocket.joblib]
        """
        return [self.model_path]

    def write_checkpoint(
        self, original: Path, destination: Path, result: dict[str, Any]
    ) -> None:
        """Replace the scaler and Ridge head, keeping the MiniRocket kernels.

        Parameters:
            original: Existing bundle path.
            destination: Temporary destination created by the transaction.
            result: Output of :meth:`fit`.

        Example:
            tuner.write_checkpoint(path, tmp, result)
        """
        self.model.scaler_ = result["scaler"]
        self.model.classifier_ = result["classifier"]
        self.model.classes_ = result["classifier"].classes_
        bundle = dict(self.bundle)
        bundle_config = dict(bundle["config"])
        bundle_config["alpha"] = float(self.options.syf_alpha)
        bundle["config"] = bundle_config
        bundle["finetune"] = result.get("finetune_meta", {})
        bundle["training_rows"] = result["split"]["train"].tolist()
        bundle["training_scope"] = {
            "source": result.get("finetune_meta", {}).get("features_dir", ""),
            "mode": result.get("input_mode", "parity"),
            "backbone": "MiniRocket parameters_ frozen",
        }
        joblib.dump(bundle, destination)
