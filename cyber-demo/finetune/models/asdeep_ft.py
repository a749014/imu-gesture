"""Head-only fine-tuning for asdeep's late-fusion IMUNet."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import torch

import asdeep_adapter
from model_registry import LABELS

from ..contracts import InputBuildError
from ..options import FinetuneOptions
from ..source import WindowSource
from ..trainer import (
    TrainConfig,
    evaluate_model,
    fit_torch,
    freeze_all_except,
    movement_to_index,
    tensorize,
)


class FusionFinetuner:
    """Fine-tune the final fusion head ``Linear(384, 10)``.

    The sequence branch (``model.seq``) and the global MLP (``model.glob``) stay
    frozen.  Both input modes reuse the checkpoint's own normalisation arrays so
    the head sees the same distribution as at inference time.

    Example:
        tuner = FusionFinetuner("asdeep_fusion", spec, ROOT, entry, options)
        inputs, mode = tuner.build_inputs(source, "parity")
        result = tuner.fit(inputs, TrainConfig())
    """

    def __init__(
        self,
        model_id: str,
        spec: dict,
        root: str | Path,
        entry: dict,
        options: FinetuneOptions,
    ) -> None:
        """Load the run directory, checkpoint and asdeep's feature helpers.

        Parameters:
            model_id: Registry id, used in reports and backup paths.
            spec: Entry from ``models.json``.
            root: The ``cyber-demo`` directory.
            entry: Entry from ``finetune_registry.json``.
            options: Per-run switches.

        Example:
            FusionFinetuner("asdeep_fusion", spec, ROOT, entry, options)
        """
        self.model_id = model_id
        self.spec = spec
        self.root = Path(root)
        self.entry = entry
        self.options = options
        self.run_dir = self.root / spec["path"]
        engine_class = asdeep_adapter._load_engine_class(self.root)
        # gravity=False: the upstream pipeline already removed gravity.
        self.engine = engine_class(self.run_dir, gravity=False)
        self.model = self.engine.model
        self.ckpt = torch.load(
            self.run_dir / "model.pt", map_location="cpu", weights_only=False
        )
        self.class_labels = [gesture.label for gesture in self.engine.cfg.gestures]
        self.class_ids = [LABELS.index(label) + 1 for label in self.class_labels]
        self.mid_to_index = movement_to_index(self.class_ids)

        self._model_module = import_module("asdeep_imu_gesture.model")
        self._features_data = import_module("asdeep_imu_gesture.features_data")
        self._scalers = self._features_data.FeatureScalers(
            seq_mean=np.asarray(self.ckpt["mean"], dtype=np.float32),
            seq_std=np.asarray(self.ckpt["std"], dtype=np.float32),
            glob_mean=np.asarray(self.ckpt["global_mean"], dtype=np.float32),
            glob_std=np.asarray(self.ckpt["global_std"], dtype=np.float32),
            glob_clip_lo=np.asarray(self.ckpt["global_clip_lo"], dtype=np.float32),
            glob_clip_hi=np.asarray(self.ckpt["global_clip_hi"], dtype=np.float32),
        )
        self.global_columns = list(self.ckpt["global_columns"])

    # ------------------------------------------------------------------ #
    # Input building
    # ------------------------------------------------------------------ #
    def build_inputs(self, source: WindowSource, mode: str) -> tuple[dict[str, Any], str]:
        """Build ``(seq, glob, labels)`` arrays for training.

        Parameters:
            source: Model-agnostic windows.
            mode: ``"parity"`` (reuse ``_prepare_fusion``) or ``"direct"``
                (read the offline feature table).

        Returns:
            ``(inputs, mode)`` where ``inputs`` has ``seq`` ``(N, 6, 400)``,
            ``glob`` ``(N, 213)`` and ``labels`` ``(N,)``.

        Example:
            inputs, mode = tuner.build_inputs(source, "parity")
        """
        if mode == "parity":
            return self._build_parity(source), "parity"
        if mode == "direct":
            return self._build_direct(source), "direct"
        raise ValueError(f"unknown input mode: {mode}")

    def _build_parity(self, source: WindowSource) -> dict[str, Any]:
        """Rebuild inputs through the inference engine's own preprocessing.

        Parameters:
            source: Windows carrying raw m/s^2 + rad/s and relative angles.

        Returns:
            Tensor-ready dict with ``seq``, ``glob`` and ``labels``.

        Example:
            inputs = tuner._build_parity(source)
        """
        seqs: list[np.ndarray] = []
        globs: list[np.ndarray] = []
        labels: list[int] = []
        for index in range(len(source)):
            angles = None if source.angles_deg is None else source.angles_deg[index]
            x_seq, x_glob = self.engine._prepare_fusion(source.raw[index], angles)
            seqs.append(x_seq[0].numpy())
            globs.append(x_glob[0].numpy())
            mid = int(source.labels[index])
            if mid not in self.mid_to_index:
                raise InputBuildError(f"MovementId {mid} is not an asdeep class")
            labels.append(self.mid_to_index[mid])
        return {
            "seq": np.stack(seqs),
            "glob": np.stack(globs),
            "labels": np.asarray(labels, dtype=np.int64),
        }

    def _build_direct(self, source: WindowSource) -> dict[str, Any]:
        """Read the offline feature table using the checkpoint's own columns.

        Parameters:
            source: Unused except for its feature folder path.

        Returns:
            Tensor-ready dict with ``seq``, ``glob`` and ``labels``.

        Example:
            inputs = tuner._build_direct(source)
        """
        try:
            table = self._features_data.load_feature_table(self.options.features_dir)
        except Exception as exc:  # noqa: BLE001 - re-raise with context
            raise InputBuildError(f"direct asdeep input failed: {exc}") from exc
        missing = [column for column in self.global_columns if column not in table.columns]
        if missing:
            raise InputBuildError(
                f"direct asdeep input is missing {len(missing)} global columns: "
                f"{missing[:5]}"
            )
        seq = self._scalers.transform_seq(table.seq)
        glob = self._scalers.transform_glob(table.global_features)
        if list(table.columns) != self.global_columns:
            index = [list(table.columns).index(column) for column in self.global_columns]
            glob = glob[:, index]
        labels = []
        for mid in table.source_labels:
            mid = int(mid)
            if mid not in self.mid_to_index:
                raise InputBuildError(f"MovementId {mid} is not an asdeep class")
            labels.append(self.mid_to_index[mid])
        return {
            "seq": seq.transpose(0, 2, 1),
            "glob": glob,
            "labels": np.asarray(labels, dtype=np.int64),
        }

    # ------------------------------------------------------------------ #
    # Training and saving
    # ------------------------------------------------------------------ #
    def evaluate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the current fusion model on an input dict.

        Parameters:
            inputs: Output of :meth:`build_inputs` for any source.

        Returns:
            Accuracy, macro-F1 and per-class recall.

        Example:
            metrics = tuner.evaluate(control_inputs)
        """
        return evaluate_model(
            self.model,
            lambda model, batch: model(batch["seq"], batch["glob"]),
            tensorize(inputs),
            len(self.class_ids),
        )

    def fit(
        self,
        inputs: dict[str, Any],
        config: TrainConfig,
        control_inputs: dict[str, Any] | None = None,
        control_baseline: dict[str, Any] | None = None,
        control_max_drop: float = 0.02,
    ) -> dict[str, Any]:
        """Train the fusion head with the shared head trainer.

        Parameters:
            inputs: Output of :meth:`build_inputs`.
            config: Training hyper-parameters.
            control_inputs: Optional original-user inputs for evaluation only.
            control_baseline: Metrics of the original model on the control set.
            control_max_drop: Maximum allowed control macro-F1 drop.

        Returns:
            A result dict containing ``best_state``, metrics and history.

        Example:
            result = tuner.fit(inputs, TrainConfig(epochs=10))
        """
        prefixes = ("head",)
        modules = [self.model.head]
        if config.unfreeze_end:
            prefixes = ("head", "glob.4", "glob.5")
            modules = [self.model.head, self.model.glob[4], self.model.glob[5]]
        freeze_all_except(self.model, prefixes)
        data = tensorize(inputs)
        control_data = tensorize(control_inputs) if control_inputs is not None else None
        result = fit_torch(
            self.model,
            lambda model, batch: model(batch["seq"], batch["glob"]),
            data,
            config,
            n_classes=len(self.class_ids),
            trainable_modules=modules,
            control_data=control_data,
            control_baseline=control_baseline,
            control_max_drop=control_max_drop,
        )
        return {
            "best_state": result["best_state"],
            "best_epoch": result["best_epoch"],
            "metrics": result["metrics"],
            "new_user_before": result["new_user_before"],
            "history": result["history"],
            "split": result["split"],
            "control": result["control"],
            "not_updated": result["not_updated"],
        }

    def weight_files(self) -> list[Path]:
        """Return the weight file touched by this finetuner.

        Example:
            tuner.weight_files()                # [run_dir / 'model.pt']
        """
        return [self.run_dir / "model.pt"]

    def write_checkpoint(
        self, original: Path, destination: Path, result: dict[str, Any]
    ) -> None:
        """Write a new ``model.pt`` with the fine-tuned head.

        Parameters:
            original: Existing checkpoint path (used only for context).
            destination: Temporary destination created by the transaction.
            result: Output of :meth:`fit`.

        Example:
            tuner.write_checkpoint(path, tmp, result)
        """
        self.model.load_state_dict(result["best_state"])
        extra = dict(self.ckpt.get("extra", {}))
        extra["finetune"] = result.get("finetune_meta", {})
        self._model_module.save_checkpoint(
            destination,
            self.model,
            self.ckpt["config"],
            self.ckpt["mean"],
            self.ckpt["std"],
            extra=extra,
            arch="fusion",
            n_global=int(self.ckpt["n_global"]),
            global_columns=self.ckpt["global_columns"],
            global_mean=self.ckpt["global_mean"],
            global_std=self.ckpt["global_std"],
            global_clip_lo=self.ckpt["global_clip_lo"],
            global_clip_hi=self.ckpt["global_clip_hi"],
        )
