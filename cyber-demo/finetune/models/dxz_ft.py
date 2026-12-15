"""Head-only fine-tuning for dxz's MoE checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import dxz_adapter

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


class MoEFinetuner:
    """Fine-tune the ``head`` sequential block of one MoE checkpoint.

    ``moe_seqonly_best.pth`` has no global branch.  ``moe_random_best.pth`` does,
    but the live adapter passes ``None`` (zeros); the default here matches that
    deployment behaviour, while ``dxz_random_global="real"`` rebuilds the 382
    offline columns for training only.

    Example:
        tuner = MoEFinetuner("dxz_seqonly", spec, ROOT, entry, options)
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
        """Load the checkpoint and rebuild the network.

        Parameters:
            model_id: Registry id.
            spec: Entry from ``models.json``.
            root: The ``cyber-demo`` directory.
            entry: Entry from ``finetune_registry.json``.
            options: Per-run switches.

        Example:
            MoEFinetuner("dxz_random", spec, ROOT, entry, options)
        """
        self.model_id = model_id
        self.spec = spec
        self.root = Path(root)
        self.entry = entry
        self.options = options
        self.ckpt_path = self.root / spec["path"]
        self.infer = dxz_adapter._load_infer_module(self.root)
        self.ckpt = self.infer.load_checkpoint(self.ckpt_path, map_location="cpu")
        self.cfg = self.ckpt["cfg"]
        self.model = self.infer.build_model(self.cfg)
        self.model.load_state_dict(self.ckpt["model_state"])
        self.seq_channels = list(self.ckpt["seq_channels"])
        self.seq_mean = np.asarray(self.ckpt["seq_mean"], dtype=np.float32)
        self.seq_std = np.asarray(self.ckpt["seq_std"], dtype=np.float32)
        self.class_ids = [int(value) for value in self.ckpt["class_ids"]]
        self.mid_to_index = movement_to_index(self.class_ids)
        self.use_global = bool(self.cfg.get("use_global", False))
        self.glob_features = list(self.ckpt.get("glob_features", []))
        self.glob_mean = np.asarray(self.ckpt["glob_mean"], dtype=np.float32)
        self.glob_std = np.asarray(self.ckpt["glob_std"], dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Input building
    # ------------------------------------------------------------------ #
    def build_inputs(self, source: WindowSource, mode: str) -> tuple[dict[str, Any], str]:
        """Build ``(seq, [glob], labels)`` arrays for one checkpoint.

        Parameters:
            source: Model-agnostic windows.
            mode: ``"parity"`` (adapter's 11-channel recipe) or ``"direct"``
                (read the 11 channels from the feature tables).

        Returns:
            ``(inputs, mode)``.

        Example:
            inputs, mode = tuner.build_inputs(source, "parity")
        """
        if mode == "parity":
            return self._build_parity(source), "parity"
        if mode == "direct":
            return self._build_direct(source), "direct"
        raise ValueError(f"unknown input mode: {mode}")

    def _labels(self, source: WindowSource) -> np.ndarray:
        """Map ``MovementId`` values to output indices.

        Parameters:
            source: Windows with ``MovementId`` labels.

        Returns:
            Integer label array ``(N,)``.

        Example:
            y = tuner._labels(source)
        """
        labels = []
        for mid in source.labels:
            mid = int(mid)
            if mid not in self.mid_to_index:
                raise InputBuildError(f"MovementId {mid} is not a dxz class")
            labels.append(self.mid_to_index[mid])
        return np.asarray(labels, dtype=np.int64)

    def _build_parity(self, source: WindowSource) -> dict[str, Any]:
        """Use ``sequence_from_window`` exactly like the live adapter.

        Parameters:
            source: Windows carrying raw m/s^2 + rad/s.

        Returns:
            Tensor-ready dict.

        Example:
            inputs = tuner._build_parity(source)
        """
        sequences = np.stack(
            [dxz_adapter.sequence_from_window(source.raw[index]) for index in range(len(source))]
        )
        sequences = (sequences - self.seq_mean) / self.seq_std
        inputs: dict[str, Any] = {
            "seq": sequences.transpose(0, 2, 1),
            "labels": self._labels(source),
        }
        if self.use_global and self.options.dxz_random_global == "real":
            inputs["glob"] = self._build_real_globals(source)
        return inputs

    def _build_direct(self, source: WindowSource) -> dict[str, Any]:
        """Read the 11 channels directly from the feature tables.

        Parameters:
            source: Windows with the resolved ``channels`` dict.

        Returns:
            Tensor-ready dict.

        Example:
            inputs = tuner._build_direct(source)
        """
        missing = [name for name in self.seq_channels if name not in source.channels]
        if missing:
            raise InputBuildError(f"missing dxz channels: {missing}")
        sequences = np.stack(
            [source.channels[name] for name in self.seq_channels], axis=2
        ).astype(np.float32)
        sequences = (sequences - self.seq_mean) / self.seq_std
        inputs: dict[str, Any] = {
            "seq": sequences.transpose(0, 2, 1),
            "labels": self._labels(source),
        }
        if self.use_global and self.options.dxz_random_global == "real":
            inputs["glob"] = self._build_real_globals(source)
        return inputs

    def _build_real_globals(self, source: WindowSource) -> np.ndarray:
        """Rebuild and normalise the checkpoint's 382 global features.

        Parameters:
            source: Windows carrying the ``global_*`` scalar columns.

        Returns:
            ``(N, 382)`` float32 array.

        Example:
            glob = tuner._build_real_globals(source)
        """
        missing = [name for name in self.glob_features if name not in source.globals]
        if missing:
            raise InputBuildError(
                f"missing dxz global columns ({len(missing)}): {missing[:5]}"
            )
        values = np.stack(
            [source.globals[name] for name in self.glob_features], axis=1
        ).astype(np.float32)
        return np.clip((values - self.glob_mean) / self.glob_std, -8.0, 8.0)

    # ------------------------------------------------------------------ #
    # Training and saving
    # ------------------------------------------------------------------ #
    def evaluate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the current MoE model on an input dict.

        Parameters:
            inputs: Output of :meth:`build_inputs` for any source.

        Returns:
            Accuracy, macro-F1 and per-class recall.

        Example:
            metrics = tuner.evaluate(control_inputs)
        """

        def forward(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Return logits from the MoE output dict."""
            return model(batch["seq"], batch.get("glob"))["logits"]

        return evaluate_model(
            self.model, forward, tensorize(inputs), len(self.class_ids)
        )

    def fit(
        self,
        inputs: dict[str, Any],
        config: TrainConfig,
        control_inputs: dict[str, Any] | None = None,
        control_baseline: dict[str, Any] | None = None,
        control_max_drop: float = 0.02,
    ) -> dict[str, Any]:
        """Train the MoE head.

        Parameters:
            inputs: Output of :meth:`build_inputs`.
            config: Training hyper-parameters.
            control_inputs: Optional original-user inputs for evaluation only.
            control_baseline: Metrics of the original model on the control set.
            control_max_drop: Maximum allowed control macro-F1 drop.

        Returns:
            Result dict with ``best_state``, metrics and history.

        Example:
            result = tuner.fit(inputs, TrainConfig())
        """
        prefixes = ("head",)
        modules = [self.model.head]
        if config.unfreeze_end:
            prefixes = ("head", "router")
            modules = [self.model.head, self.model.router]
        freeze_all_except(self.model, prefixes)
        data = tensorize(inputs)
        control_data = tensorize(control_inputs) if control_inputs is not None else None

        def forward(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Return logits from the MoE output dict."""
            output = model(batch["seq"], batch.get("glob"))
            return output["logits"]

        result = fit_torch(
            self.model,
            forward,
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
        """Return the checkpoint path.

        Example:
            tuner.weight_files()                # [moe_seqonly_best.pth]
        """
        return [self.ckpt_path]

    def write_checkpoint(
        self, original: Path, destination: Path, result: dict[str, Any]
    ) -> None:
        """Write a checkpoint with the same keys as the original.

        Parameters:
            original: Existing checkpoint path.
            destination: Temporary destination created by the transaction.
            result: Output of :meth:`fit`.

        Example:
            tuner.write_checkpoint(path, tmp, result)
        """
        payload = dict(self.ckpt)
        payload["model_state"] = result["best_state"]
        meta = dict(payload.get("meta", {}))
        meta["finetune"] = result.get("finetune_meta", {})
        payload["meta"] = meta
        torch.save(payload, destination)
