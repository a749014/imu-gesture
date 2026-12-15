"""Head-only fine-tuning for lqc's TCN + LSTM checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import lqc_adapter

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


class TCNLSTMFineTuner:
    """Fine-tune lqc's final ``head`` sequential block.

    The stem, both TCN blocks and the LSTM stay frozen.  Inputs are rebuilt
    with the adapter's own 20-channel recipe and the checkpoint's
    ``norm_stats.npz``.

    Example:
        tuner = TCNLSTMFineTuner("lqc_tcnlstm", spec, ROOT, entry, options)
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
        """Load the checkpoint, network code and normalisation statistics.

        Parameters:
            model_id: Registry id.
            spec: Entry from ``models.json``.
            root: The ``cyber-demo`` directory.
            entry: Entry from ``finetune_registry.json``.
            options: Per-run switches.

        Example:
            TCNLSTMFineTuner("lqc_tcnlstm", spec, ROOT, entry, options)
        """
        self.model_id = model_id
        self.spec = spec
        self.root = Path(root)
        self.entry = entry
        self.options = options
        self.run_dir = self.root / spec["path"]
        self.ckpt = torch.load(
            self.run_dir / "model.pt", map_location="cpu", weights_only=False
        )
        self.config = self.ckpt["config"]
        model_dir = self.run_dir.parents[2]  # .../lqc/model
        self.net = lqc_adapter._load_module("lqc_net", model_dir / "net.py")
        self.model = self.net.GestureNet(
            int(self.config["n_seq_channels"]),
            int(self.config["n_global"]),
            hidden=int(self.config["hidden"]),
            dropout=float(self.config["dropout"]),
        )
        self.model.load_state_dict(self.ckpt["state_dict"])
        self.channels = list(self.config["seq_channels"])
        with np.load(self.run_dir / "norm_stats.npz") as stats:
            self.mean = stats["seq_mean"].astype(np.float32)
            self.std = stats["seq_std"].astype(np.float32)
        self.mid_to_index = movement_to_index(list(range(1, 11)))

    # ------------------------------------------------------------------ #
    # Input building
    # ------------------------------------------------------------------ #
    def build_inputs(self, source: WindowSource, mode: str) -> tuple[dict[str, Any], str]:
        """Build the ``(N, 20, 400)`` sequence tensor.

        Parameters:
            source: Model-agnostic windows.
            mode: ``"parity"`` (adapter recipe) or ``"direct"`` (feature
                tables).

        Returns:
            ``({"seq", "labels"}, mode)``.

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

        Example:
            y = tuner._labels(source)
        """
        labels = []
        for mid in source.labels:
            mid = int(mid)
            if mid not in self.mid_to_index:
                raise InputBuildError(f"MovementId {mid} is not an lqc class")
            labels.append(self.mid_to_index[mid])
        return np.asarray(labels, dtype=np.int64)

    def _build_parity(self, source: WindowSource) -> dict[str, Any]:
        """Rebuild the 20 channels with ``sequence_from_window``.

        Example:
            inputs = tuner._build_parity(source)
        """
        sequences = np.stack(
            [lqc_adapter.sequence_from_window(source.raw[index]) for index in range(len(source))]
        )
        sequences = (sequences - self.mean) / self.std
        return {
            "seq": sequences.transpose(0, 2, 1),
            "labels": self._labels(source),
        }

    def _build_direct(self, source: WindowSource) -> dict[str, Any]:
        """Read the 20 channels directly from the feature tables.

        Example:
            inputs = tuner._build_direct(source)
        """
        missing = [name for name in self.channels if name not in source.channels]
        if missing:
            raise InputBuildError(f"missing lqc channels: {missing}")
        sequences = np.stack(
            [source.channels[name] for name in self.channels], axis=2
        ).astype(np.float32)
        sequences = (sequences - self.mean) / self.std
        return {
            "seq": sequences.transpose(0, 2, 1),
            "labels": self._labels(source),
        }

    # ------------------------------------------------------------------ #
    # Training and saving
    # ------------------------------------------------------------------ #
    def evaluate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate the current TCN + LSTM model on an input dict.

        Parameters:
            inputs: Output of :meth:`build_inputs` for any source.

        Returns:
            Accuracy, macro-F1 and per-class recall.

        Example:
            metrics = tuner.evaluate(control_inputs)
        """

        def forward(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Return logits with an all-valid mask and no global branch."""
            sequence = batch["seq"]
            valid = torch.ones(
                sequence.shape[0], sequence.shape[2], dtype=torch.bool, device=sequence.device
            )
            glob = torch.zeros(
                sequence.shape[0], 0, dtype=torch.float32, device=sequence.device
            )
            return model(sequence, valid, glob)

        return evaluate_model(self.model, forward, tensorize(inputs), 10)

    def fit(
        self,
        inputs: dict[str, Any],
        config: TrainConfig,
        control_inputs: dict[str, Any] | None = None,
        control_baseline: dict[str, Any] | None = None,
        control_max_drop: float = 0.02,
    ) -> dict[str, Any]:
        """Train the classification head.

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
        freeze_all_except(self.model, ("head",))
        data = tensorize(inputs)
        control_data = tensorize(control_inputs) if control_inputs is not None else None

        def forward(model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
            """Return logits with an all-valid mask and no global branch."""
            sequence = batch["seq"]
            valid = torch.ones(
                sequence.shape[0], sequence.shape[2], dtype=torch.bool, device=sequence.device
            )
            glob = torch.zeros(
                sequence.shape[0], 0, dtype=torch.float32, device=sequence.device
            )
            return model(sequence, valid, glob)

        result = fit_torch(
            self.model,
            forward,
            data,
            config,
            n_classes=10,
            trainable_modules=[self.model.head],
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
            tuner.weight_files()                # [g2_s42 / 'model.pt']
        """
        return [self.run_dir / "model.pt"]

    def write_checkpoint(
        self, original: Path, destination: Path, result: dict[str, Any]
    ) -> None:
        """Write ``model.pt`` with the fine-tuned head and original config.

        Parameters:
            original: Existing checkpoint path.
            destination: Temporary destination created by the transaction.
            result: Output of :meth:`fit`.

        Example:
            tuner.write_checkpoint(path, tmp, result)
        """
        torch.save(
            {
                "state_dict": result["best_state"],
                "config": self.config,
                "finetune": result.get("finetune_meta", {}),
            },
            destination,
        )
