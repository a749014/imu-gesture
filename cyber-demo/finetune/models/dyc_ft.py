"""Head-only fine-tuning for dyc's four-checkpoint ensemble."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

import dyc_adapter
from model_registry import LABELS

from ..contracts import InputBuildError
from ..options import FinetuneOptions
from ..source import WindowSource
from ..trainer import (
    TrainConfig,
    classification_metrics,
    evaluate_model,
    fit_torch,
    freeze_all_except,
    movement_to_index,
    tensorize,
)


class EnsembleFinetuner:
    """Fine-tune the final ``head`` of every checkpoint in ``dyc_a9``.

    Each checkpoint is a 9-class ``IMUNet`` (no 无动作), so windows with
    MovementId=10 are dropped.  The default 6-axis mode integrates the gyro
    exactly like the live engine; the optional 9-axis mode uses the feature
    table's relative angles instead.

    Example:
        tuner = EnsembleFinetuner("dyc_a9", spec, ROOT, entry, options)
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
        """Load all four run directories and their checkpoints.

        Parameters:
            model_id: Registry id.
            spec: Entry from ``models.json`` (``path`` is a list of runs).
            root: The ``cyber-demo`` directory.
            entry: Entry from ``finetune_registry.json``.
            options: Per-run switches.

        Example:
            EnsembleFinetuner("dyc_a9", spec, ROOT, entry, options)
        """
        self.model_id = model_id
        self.spec = spec
        self.root = Path(root)
        self.entry = entry
        self.options = options
        paths = spec["path"] if isinstance(spec["path"], list) else [spec["path"]]
        self.runs = [self.root / path for path in paths]
        engine_class = dyc_adapter._load_engine_class(self.root)
        self.engine = engine_class(self.runs, gravity=False)
        self.heads = list(self.engine._heads)

        self.head_info: list[dict[str, Any]] = []
        for run in self.runs:
            checkpoint = torch.load(
                run / "model.pt", map_location="cpu", weights_only=False
            )
            names = [gesture["label"] for gesture in checkpoint["config"]["gestures"]]
            class_ids = [LABELS.index(name) + 1 for name in names]
            self.head_info.append(
                {
                    "run_dir": run,
                    "ckpt": checkpoint,
                    "names": names,
                    "class_ids": class_ids,
                    "mid_to_index": movement_to_index(class_ids),
                }
            )

        self.primary_names = [gesture.label for gesture in self.engine.cfg.gestures]
        self.primary_ids = [LABELS.index(name) + 1 for name in self.primary_names]
        self.primary_mid_to_index = movement_to_index(self.primary_ids)

    # ------------------------------------------------------------------ #
    # Input building
    # ------------------------------------------------------------------ #
    def build_inputs(self, source: WindowSource, mode: str) -> tuple[dict[str, Any], str]:
        """Build one input dict per ensemble member.

        Parameters:
            source: Model-agnostic windows.
            mode: ``"parity"`` (engine ``_prepare``) or ``"direct"`` (feature
                tables).

        Returns:
            ``({"heads": [{"seq", "labels", "mid_to_index"}, ...]}, mode)``.

        Example:
            inputs, mode = tuner.build_inputs(source, "parity")
        """
        if mode == "parity":
            return {"heads": self._build_parity(source)}, "parity"
        if mode == "direct":
            return {"heads": self._build_direct(source)}, "direct"
        raise ValueError(f"unknown input mode: {mode}")

    def _build_parity(self, source: WindowSource) -> list[dict[str, Any]]:
        """Reuse the engine's per-head ``_prepare`` (6-axis integration).

        Parameters:
            source: Windows carrying raw m/s^2 + rad/s.

        Returns:
            One dict per head with ``seq`` and ``labels``.

        Example:
            heads = tuner._build_parity(source)
        """
        per_head: list[dict[str, Any]] = []
        for head, info in zip(self.heads, self.head_info):
            sequences: list[np.ndarray] = []
            labels: list[int] = []
            for index in range(len(source)):
                mid = int(source.labels[index])
                if mid not in info["mid_to_index"]:
                    continue
                window = self._window_for_head(source, index)
                prepared = self.engine._prepare(window, head)
                sequences.append(prepared[0].numpy())
                labels.append(info["mid_to_index"][mid])
            if not sequences:
                raise InputBuildError(
                    f"{info['run_dir'].name}: no windows overlap its class set"
                )
            per_head.append(
                {
                    "seq": np.stack(sequences),
                    "labels": np.asarray(labels, dtype=np.int64),
                    "mid_to_index": info["mid_to_index"],
                }
            )
        return per_head

    def _window_for_head(self, source: WindowSource, index: int) -> np.ndarray:
        """Return the 6- or 9-column window the engine should featurise.

        Parameters:
            source: Windows with raw m/s^2 + rad/s and optional angles.
            index: Row to extract.

        Returns:
            ``(400, 6)`` for deployment parity or ``(400, 9)`` when the
            feature table's relative angles are requested.

        Example:
            window = tuner._window_for_head(source, 0)
        """
        if self.options.dyc_angle == 9:
            if source.angles_deg is None:
                raise InputBuildError(
                    "dyc_angle=9 requires seq_angle_rel_x/y/z in the feature folder"
                )
            return np.concatenate(
                [source.raw[index], source.angles_deg[index]], axis=1
            )
        return source.raw[index]

    def _build_direct(self, source: WindowSource) -> list[dict[str, Any]]:
        """Read the 9 channels and apply the same per-head normalisation.

        Parameters:
            source: Windows with resolved channels.

        Returns:
            One dict per head with ``seq`` and ``labels``.

        Example:
            heads = tuner._build_direct(source)
        """
        base_names = (
            "lin_acc_x", "lin_acc_y", "lin_acc_z",
            "gyro_x", "gyro_y", "gyro_z",
        )
        missing = [name for name in base_names if name not in source.channels]
        if missing:
            raise InputBuildError(f"missing dyc channels: {missing}")
        base = np.stack(
            [source.channels[name] for name in base_names], axis=2
        ).astype(np.float32)
        raw9 = np.zeros((len(source), base.shape[1], 9), dtype=np.float32)
        raw9[:, :, :6] = base
        if self.options.dyc_angle == 9:
            angle_names = ("angle_rel_x", "angle_rel_y", "angle_rel_z")
            missing_angle = [
                name for name in angle_names if name not in source.channels
            ]
            if missing_angle:
                raise InputBuildError(
                    f"dyc_angle=9 requires angle channels: {missing_angle}"
                )
            raw9[:, :, 6:9] = np.stack(
                [source.channels[name] for name in angle_names], axis=2
            )
        else:
            # Match the engine's 6-axis path: integrate gyro (deg/s) over time.
            angle = np.cumsum(raw9[:, :, 3:6] / self.engine.fs, axis=1)
            angle -= angle[:, :1, :]
            raw9[:, :, 6:9] = angle

        per_head: list[dict[str, Any]] = []
        for head, info in zip(self.heads, self.head_info):
            keep = np.array(
                [int(mid) in info["mid_to_index"] for mid in source.labels], dtype=bool
            )
            values = raw9[keep].copy()
            values = self._normalise_like_head(values, head)
            labels = np.asarray(
                [info["mid_to_index"][int(mid)] for mid in source.labels[keep]],
                dtype=np.int64,
            )
            per_head.append(
                {
                    "seq": values.transpose(0, 2, 1),
                    "labels": labels,
                    "mid_to_index": info["mid_to_index"],
                }
            )
        return per_head

    @staticmethod
    def _normalise_like_head(values: np.ndarray, head: dict) -> np.ndarray:
        """Apply the engine's per-window and channel normalisation to ``(N,T,C)``.

        Parameters:
            values: ``(N, T, 9)`` g + deg/s + degrees.
            head: Engine head dictionary with ``pwin``, ``nn``, ``mean``, ``std``.

        Returns:
            Normalised ``(N, T, 9)`` array.

        Example:
            values = EnsembleFinetuner._normalise_like_head(values, head)
        """
        values = values.astype(np.float32, copy=True)
        if head["pwin"]:
            n_norm = head["nn"] or values.shape[2]
            block = values[:, :, :n_norm]
            mean = block.mean(axis=1, keepdims=True)
            std = block.std(axis=1, keepdims=True)
            std[std < 1e-3] = 1.0
            values[:, :, :n_norm] = (block - mean) / std
            if n_norm < values.shape[2]:
                values[:, :, n_norm:] = values[:, :, n_norm:] / 30.0
        return (values - head["mean"]) / head["std"]

    # ------------------------------------------------------------------ #
    # Training and saving
    # ------------------------------------------------------------------ #
    def evaluate(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Evaluate every ensemble member on an input dict.

        Parameters:
            inputs: Output of :meth:`build_inputs` for any source.

        Returns:
            Mean accuracy/macro-F1 plus a ``per_head`` breakdown.

        Example:
            metrics = tuner.evaluate(control_inputs)
        """
        per_head: dict[str, Any] = {}
        metric_list: list[dict[str, Any]] = []
        for index, head in enumerate(self.heads):
            data = inputs["heads"][index]
            metrics = evaluate_model(
                head["model"],
                lambda model, batch: model(batch["seq"]),
                tensorize({"seq": data["seq"], "labels": data["labels"]}),
                len(data["mid_to_index"]),
            )
            name = self.head_info[index]["run_dir"].name
            per_head[name] = metrics
            metric_list.append(metrics)
        return {**self._mean_metric_dicts(metric_list), "per_head": per_head}

    def fit(
        self,
        inputs: dict[str, Any],
        config: TrainConfig,
        control_inputs: dict[str, Any] | None = None,
        control_baseline: dict[str, Any] | None = None,
        control_max_drop: float = 0.02,
    ) -> dict[str, Any]:
        """Train every ensemble head and compute the ensemble validation score.

        Parameters:
            inputs: Output of :meth:`build_inputs`.
            config: Training hyper-parameters.
            control_inputs: Optional original-user inputs for evaluation only.
            control_baseline: Metrics of the original heads on the control set.
            control_max_drop: Maximum allowed control macro-F1 drop per head.

        Returns:
            Result dict with per-head states, metrics and the ensemble metric.

        Example:
            result = tuner.fit(inputs, TrainConfig())
        """
        control_before = (control_baseline or {}).get("per_head", {})
        head_results: list[dict[str, Any]] = []
        control_results: dict[str, Any] = {}
        for index, (head, data) in enumerate(zip(self.heads, inputs["heads"])):
            model = head["model"]
            freeze_all_except(model, ("head",))
            tensor_data = tensorize(
                {"seq": data["seq"], "labels": data["labels"]}
            )
            control_data = None
            if control_inputs is not None:
                control_head = control_inputs["heads"][index]
                control_data = tensorize(
                    {"seq": control_head["seq"], "labels": control_head["labels"]}
                )
            name = self.head_info[index]["run_dir"].name
            result = fit_torch(
                model,
                lambda network, batch: network(batch["seq"]),
                tensor_data,
                config,
                n_classes=len(data["mid_to_index"]),
                trainable_modules=[model.head],
                control_data=control_data,
                control_baseline=control_before.get(name),
                control_max_drop=control_max_drop,
            )
            head_results.append(
                {
                    "run_dir": self.head_info[index]["run_dir"],
                    "state_dict": result["best_state"],
                    "best_epoch": result["best_epoch"],
                    "metrics": result["metrics"],
                    "new_user_before": result["new_user_before"],
                    "history": result["history"],
                    "split": result["split"],
                    "control": result["control"],
                    "not_updated": result["not_updated"],
                }
            )
            control_results[name] = result["control"]

        ensemble = self._ensemble_metrics(inputs["heads"], head_results)
        control_summary = None
        if control_inputs is not None and control_before:
            before = self._mean_metric_dicts(
                [control_before[name] for name in control_before]
            )
            after_values = [
                value["after"]
                for value in control_results.values()
                if value and value.get("after")
            ]
            after = self._mean_metric_dicts(after_values) if after_values else {}
            control_summary = {
                "before": before,
                "after": after,
                "delta": {
                    key: float(after[key] - before[key])
                    for key in ("accuracy", "macro_f1")
                    if key in before and key in after
                },
                "per_head": control_results,
                "max_drop": float(control_max_drop),
                "constraint_ok": all(
                    (value or {}).get("constraint_ok", True)
                    for value in control_results.values()
                ),
                "rejected_epochs": sum(
                    (value or {}).get("rejected_epochs", 0)
                    for value in control_results.values()
                ),
            }
        return {
            "heads": head_results,
            "metrics": ensemble or self._mean_head_metrics(head_results),
            "new_user_before": self._mean_metric_dicts(
                [result["new_user_before"] for result in head_results]
            ),
            "ensemble_metrics": ensemble,
            "per_head_metrics": {
                result["run_dir"].name: result["metrics"] for result in head_results
            },
            "per_head_splits": {
                result["run_dir"].name: {
                    "train": len(result["split"]["train"]),
                    "val": len(result["split"]["val"]),
                }
                for result in head_results
            },
            "history": {
                result["run_dir"].name: result["history"] for result in head_results
            },
            "split": head_results[0]["split"],
            "control": control_summary,
            "not_updated": all(result["not_updated"] for result in head_results),
        }

    @staticmethod
    def _mean_metric_dicts(metric_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Average accuracy and macro-F1 across metric dictionaries.

        Parameters:
            metric_list: Per-head metrics.

        Returns:
            A compact metrics dict labelled ``aggregation="mean_of_heads"``.

        Example:
            metrics = EnsembleFinetuner._mean_metric_dicts([m1, m2])
        """
        if not metric_list:
            return {}
        return {
            "accuracy": float(np.mean([item["accuracy"] for item in metric_list])),
            "macro_f1": float(np.mean([item["macro_f1"] for item in metric_list])),
            "per_class_recall": {},
            "support": {},
            "aggregation": "mean_of_heads",
        }

    @staticmethod
    def _mean_head_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
        """Average accuracy and macro-F1 across the ensemble members.

        Parameters:
            results: Per-head training results.

        Returns:
            A compact metrics dict labelled ``aggregation="mean_of_heads"``.

        Example:
            metrics = EnsembleFinetuner._mean_head_metrics(results)
        """
        return EnsembleFinetuner._mean_metric_dicts(
            [item["metrics"] for item in results]
        )

    def _ensemble_metrics(
        self,
        inputs: list[dict[str, Any]],
        results: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Average the four heads on the shared validation rows.

        Parameters:
            inputs: Per-head input dicts.
            results: Per-head training results.

        Returns:
            Ensemble metrics, or ``None`` when the heads do not share a class
            set.

        Example:
            metrics = tuner._ensemble_metrics(inputs["heads"], results)
        """
        class_sets = [set(data["mid_to_index"]) for data in inputs]
        if any(class_set != class_sets[0] for class_set in class_sets[1:]):
            return None
        labels0 = inputs[0]["labels"]
        if any(not np.array_equal(labels0, data["labels"]) for data in inputs[1:]):
            return None
        valid = results[0]["split"]["val"]
        if len(valid) == 0:
            return None

        probabilities = []
        for index, (head, result) in enumerate(zip(self.heads, results)):
            model = head["model"]
            model.load_state_dict(result["state_dict"])
            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                sequence = torch.as_tensor(
                    inputs[index]["seq"][valid], dtype=torch.float32, device=device
                )
                logits = model(sequence)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
            mapped = np.zeros((len(valid), len(self.primary_ids)), dtype=np.float64)
            mapped[:, head["map"]] = probs
            probabilities.append(mapped)
        ensemble = np.mean(probabilities, axis=0)
        predictions = ensemble.argmax(axis=1)
        inverse = {value: key for key, value in inputs[0]["mid_to_index"].items()}
        truth = np.asarray(
            [self.primary_mid_to_index[inverse[int(label)]] for label in labels0[valid]],
            dtype=np.int64,
        )
        return classification_metrics(truth, predictions, len(self.primary_ids))

    def weight_files(self) -> list[Path]:
        """Return all four ``model.pt`` paths.

        Example:
            tuner.weight_files()
        """
        return [info["run_dir"] / "model.pt" for info in self.head_info]

    def write_checkpoint(
        self, original: Path, destination: Path, result: dict[str, Any]
    ) -> None:
        """Write one run's checkpoint with its fine-tuned head.

        Parameters:
            original: Existing ``model.pt`` path.
            destination: Temporary destination created by the transaction.
            result: Output of :meth:`fit`.

        Example:
            tuner.write_checkpoint(run / "model.pt", tmp, result)
        """
        run_dir = Path(original).parent
        info = next((item for item in self.head_info if item["run_dir"] == run_dir), None)
        if info is None:
            raise KeyError(f"no checkpoint metadata for {original}")
        head_result = next(
            item for item in result["heads"] if item["run_dir"] == run_dir
        )
        payload = dict(info["ckpt"])
        payload["state_dict"] = head_result["state_dict"]
        extra = dict(payload.get("extra", {}))
        extra["finetune"] = result.get("finetune_meta", {})
        payload["extra"] = extra
        torch.save(payload, destination)
