"""Public ``adjust`` API and command-line entry point.

``models.json`` decides which inference adapter a model uses; this module looks
that adapter up in ``finetune_registry.json`` and calls the matching fine-tuner.
The default input mode is ``auto``: parity (the inference adapter's own
preprocessing) first, then direct feature-table assembly as a fallback.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .contracts import FeatureContract, FeatureContractError, InputBuildError
from .json_policy import apply_policy
from .options import FinetuneOptions
from .report import write_report
from .source import FeatureCsvSource
from .storage import WeightTransaction, append_manifest, backup_target, sha256_file
from .trainer import TrainConfig

MODELS_JSON = ROOT / "models.json"
REGISTRY_JSON = ROOT / "finetune_registry.json"
CONTRACT_JSON = ROOT / "feature_contract.json"


def adjust(
    target: str | Path,
    features_dir: str | Path = "features_new_user",
    *,
    train: TrainConfig | None = None,
    options: FinetuneOptions | None = None,
    input_mode: str = "auto",
    backup_dir: str | Path = "weights_backup",
    json_policy: str = "none",
    dry_run: bool = False,
    save: bool = True,
    check_parity: bool = False,
    report_dir: str | Path | None = "finetune_reports",
    control_features: str | Path | None = "finetune/features",
    control_max_drop: float = 0.02,
) -> dict[str, Any]:
    """Fine-tune one model's head on a new user's feature folder.

    Parameters:
        target: Registry id (e.g. ``"dxz_seqonly"``) or a checkpoint/run path
            present in ``models.json``.
        features_dir: Folder with the 11 new-user feature CSVs.
        train: Training hyper-parameters; defaults to :class:`TrainConfig`.
        options: Model-specific switches; ``features_dir`` is always overwritten
            from the ``features_dir`` argument.
        input_mode: ``"auto"`` (parity then direct), ``"parity"`` or
            ``"direct"``.
        backup_dir: Root for ``_bak`` copies and ``manifest.json``.
        json_policy: ``"none"`` (default), ``"append"`` or ``"replace"``.
        dry_run: Build inputs only; no training and no file writes.
        save: When false, train but leave every weight file untouched.
        check_parity: Compare parity and direct tensors before training.
        report_dir: Folder for the JSON report; ``None`` disables it.
        control_features: Original-user evaluation folder (default
            ``finetune/features``).  It is never trained on.
        control_max_drop: Maximum allowed control macro-F1 drop; epochs that
            exceed it are rejected and the original head is kept as a fallback.

    Returns:
        A JSON-friendly summary containing the model id, input mode, metrics,
        control-set comparison, backup paths and report path.

    Raises:
        KeyError: If the target or its adapter is not registered.
        FeatureContractError: If the feature folder cannot be read.
        ValueError: For invalid modes or hyper-parameters.

    Example:
        adjust("dxz_seqonly", "features_new_user", train=TrainConfig(epochs=10))
    """
    config = _load_json(MODELS_JSON)
    registry = _load_json(REGISTRY_JSON)
    model_id = resolve_model_id(target, config, ROOT)
    spec = config["models"][model_id]
    adapter = spec["adapter"]
    entry = registry.get("adapters", {}).get(adapter)
    if entry is None:
        raise KeyError(
            f"adapter {adapter!r} has no entry in {REGISTRY_JSON.name}; "
            f"add one before fine-tuning {model_id}"
        )

    features_path = Path(features_dir)
    contract = FeatureContract.load(CONTRACT_JSON)
    source = FeatureCsvSource(features_path, contract).load()

    train = train or TrainConfig()
    options = options or FinetuneOptions(features_dir=features_path)
    options.features_dir = features_path
    finetuner_class = _import_class(entry["finetuner"])
    finetuner = finetuner_class(model_id, spec, ROOT, entry, options)

    inputs, used_mode = _build_inputs(finetuner, source, input_mode)
    if check_parity:
        _check_parity(finetuner, source)

    control_source = None
    control_inputs = None
    control_before = None
    control_path: Path | None = None
    if control_features:
        control_path = Path(control_features)
        if not control_path.is_absolute() and (ROOT / control_path).is_dir():
            control_path = ROOT / control_path
        if control_path.is_dir():
            control_source = FeatureCsvSource(control_path, contract).load()
            try:
                control_inputs, _ = finetuner.build_inputs(control_source, used_mode)
                control_before = finetuner.evaluate(control_inputs)
            except (FeatureContractError, InputBuildError, KeyError, FileNotFoundError) as exc:
                print(f"[warn] control evaluation skipped ({exc})")
                control_inputs = None
                control_before = None
        else:
            print(
                f"[warn] control feature folder not found: {control_path}; "
                "continuing without control"
            )

    summary = {
        "model_id": model_id,
        "adapter": adapter,
        "features_dir": str(features_path.resolve()),
        "input_mode": used_mode,
        "windows": len(source),
        "class_counts": _class_counts(source.labels),
        "inputs": _summarize_inputs(inputs),
    }
    if control_source is not None:
        summary["control_features"] = str(control_path.resolve())
        summary["control_windows"] = len(control_source)
        summary["control_before"] = _jsonify(control_before or {})
    if dry_run:
        summary["dry_run"] = True
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
        return summary

    train.validate()
    result = finetuner.fit(
        inputs,
        train,
        control_inputs=control_inputs,
        control_baseline=control_before,
        control_max_drop=control_max_drop,
    )
    result["input_mode"] = used_mode
    result["finetune_meta"] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": model_id,
        "adapter": adapter,
        "features_dir": str(features_path.resolve()),
        "input_mode": used_mode,
        "train_config": asdict(train),
        "metrics": _jsonify(result.get("metrics", {})),
        "new_user_before": _jsonify(result.get("new_user_before", {})),
        "control": _jsonify(result.get("control", {})),
        "control_features": str(control_path.resolve()) if control_source is not None else "",
        "options": {
            "syf_alpha": options.syf_alpha,
            "dxz_random_global": options.dxz_random_global,
            "dyc_angle": options.dyc_angle,
        },
    }

    not_updated = bool(result.get("not_updated"))
    save_info: dict[str, Any] = {}
    json_info: dict[str, Any] = {"policy": json_policy, "model_id": model_id}
    if save and not not_updated:
        save_info = _save_all(finetuner, result, backup_dir, ROOT)
        json_info = apply_policy(MODELS_JSON, model_id, json_policy, result["finetune_meta"])
    elif save and not_updated:
        save_info = {"skipped": "control constraint rejected every epoch"}
        json_info = {"policy": json_policy, "model_id": model_id, "skipped": "not_updated"}

    report = {
        **summary,
        "train_config": asdict(train),
        "metrics": _jsonify(result.get("metrics", {})),
        "new_user_before": _jsonify(result.get("new_user_before", {})),
        "new_user_after": _jsonify(result.get("metrics", {})),
        "train_metrics": _jsonify(result.get("train_metrics", {})),
        "per_head_metrics": _jsonify(result.get("per_head_metrics", {})),
        "per_head_splits": _jsonify(result.get("per_head_splits", {})),
        "ensemble_metrics": _jsonify(result.get("ensemble_metrics", {})),
        "control": _jsonify(result.get("control", {})),
        "control_max_drop": float(control_max_drop),
        "not_updated": not_updated,
        "best_epoch": result.get("best_epoch"),
        "history": _jsonify(result.get("history", {})),
        "split": _jsonify(result.get("split", {})),
        "backup": save_info,
        "json": json_info,
        "saved": bool(save and not not_updated),
    }
    report_path = write_report(report_dir, model_id, report) if report_dir else None
    return {
        **report,
        "report_path": str(report_path) if report_path else "",
    }


def resolve_model_id(target: str | Path, config: dict, root: str | Path) -> str:
    """Resolve a registry id or weight/run path to a model id.

    Parameters:
        target: Model id or a path to a checkpoint / run directory.
        config: Parsed ``models.json``.
        root: Repository root used to resolve relative paths.

    Returns:
        The unique matching model id.

    Raises:
        KeyError: If no model matches or a path matches several models.

    Example:
        resolve_model_id("dxz/moe_seqonly_best.pth", config, ROOT)
        # 'dxz_seqonly'
    """
    text = str(target)
    models = config.get("models", {})
    if text in models:
        return text
    path = Path(text)
    path = path.resolve() if path.is_absolute() else (Path(root) / path).resolve()
    matches: set[str] = set()
    for model_id, spec in models.items():
        items = spec["path"] if isinstance(spec["path"], list) else [spec["path"]]
        for item in items:
            candidate = Path(item)
            candidate = (
                candidate.resolve()
                if candidate.is_absolute()
                else (Path(root) / candidate).resolve()
            )
            if path == candidate or path.parent == candidate:
                matches.add(model_id)
    if len(matches) == 1:
        return matches.pop()
    if not matches:
        raise KeyError(f"cannot find {text!r} in models.json")
    raise KeyError(f"path {text!r} matches several models: {sorted(matches)}")


def _build_inputs(
    finetuner: Any, source: Any, mode: str
) -> tuple[dict[str, Any], str]:
    """Build inputs with the requested mode and ``auto`` fallback.

    Parameters:
        finetuner: A model-specific fine-tuner.
        source: Loaded :class:`WindowSource`.
        mode: ``"auto"``, ``"parity"`` or ``"direct"``.

    Returns:
        ``(inputs, used_mode)``.

    Example:
        inputs, used = _build_inputs(tuner, source, "auto")
    """
    if mode == "parity":
        return finetuner.build_inputs(source, "parity")
    if mode == "direct":
        return finetuner.build_inputs(source, "direct")
    if mode != "auto":
        raise ValueError(f"unknown input mode: {mode}")
    try:
        return finetuner.build_inputs(source, "parity")
    except (FeatureContractError, InputBuildError, FileNotFoundError, KeyError) as exc:
        print(f"[warn] parity input failed ({exc}); falling back to direct")
        return finetuner.build_inputs(source, "direct")


def _save_all(
    finetuner: Any, result: dict[str, Any], backup_dir: str | Path, root: Path
) -> dict[str, Any]:
    """Back up old weights and install the new files transactionally.

    Parameters:
        finetuner: Model-specific fine-tuner.
        result: Output of ``finetuner.fit`` plus ``finetune_meta``.
        backup_dir: Root for ``_bak`` files.
        root: Repository root.

    Returns:
        ``{"backups", "old_sha256", "new_sha256"}``.

    Example:
        info = _save_all(tuner, result, "weights_backup", ROOT)
    """
    originals = [Path(path) for path in finetuner.weight_files()]
    transaction = WeightTransaction()
    for original in originals:
        transaction.stage(
            original,
            lambda temporary, source_path=original: finetuner.write_checkpoint(
                source_path, temporary, result
            ),
        )
    backups: dict[Path, Path] = {}
    used: set[Path] = set()
    for original in originals:
        target = backup_target(original, backup_dir, finetuner.model_id, root)
        if target in used:
            # Multiple same-named files (e.g. four ``model.pt`` copies outside
            # the repository) must never share one backup path.
            target = target.with_name(
                f"{target.stem}_{original.parent.name}{target.suffix}"
            )
        used.add(target)
        backups[original] = target
    old_sha = {str(original): sha256_file(original) for original in originals}
    transaction.commit(backups)
    new_sha = {str(original): sha256_file(original) for original in originals}

    entries = [
        {
            "model_id": finetuner.model_id,
            "original": str(original),
            "backup": str(backups[original]),
            "sha256_old": old_sha[str(original)],
            "sha256_new": new_sha[str(original)],
            "timestamp": result.get("finetune_meta", {}).get("timestamp", ""),
            "input_mode": result.get("input_mode", ""),
            "metrics": _jsonify(result.get("metrics", {})),
        }
        for original in originals
    ]
    append_manifest(Path(backup_dir) / "manifest.json", entries)
    return {
        "backups": {str(original): str(backups[original]) for original in originals},
        "old_sha256": old_sha,
        "new_sha256": new_sha,
    }


def _check_parity(finetuner: Any, source: Any) -> None:
    """Print the maximum difference between parity and direct tensors.

    Parameters:
        finetuner: Model-specific fine-tuner.
        source: Loaded windows.

    Returns:
        None. Differences are printed to stdout.

    Example:
        _check_parity(tuner, source)
    """
    parity, _ = finetuner.build_inputs(source, "parity")
    direct, _ = finetuner.build_inputs(source, "direct")
    print("[parity] comparing parity and direct inputs")
    _compare(parity, direct, "")


def _compare(left: Any, right: Any, prefix: str) -> None:
    """Recursively compare two nested input dicts.

    Example:
        _compare(parity, direct, "")
    """
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(set(left) & set(right)):
            _compare(left[key], right[key], f"{prefix}.{key}" if prefix else key)
        only_left = sorted(set(left) - set(right))
        only_right = sorted(set(right) - set(left))
        if only_left or only_right:
            print(f"{prefix}: keys only in parity={only_left}, only in direct={only_right}")
        return
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            print(f"{prefix}: list lengths {len(left)} vs {len(right)}")
            return
        for index, (a, b) in enumerate(zip(left, right)):
            _compare(a, b, f"{prefix}[{index}]")
        return
    if isinstance(left, np.ndarray) and isinstance(right, np.ndarray):
        if left.shape != right.shape:
            print(f"{prefix}: shape {left.shape} vs {right.shape}")
            return
        diff = (
            float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
            if left.size
            else 0.0
        )
        print(f"{prefix}: shape={left.shape} max_abs_diff={diff:.3g}")
        return
    if left != right:
        print(f"{prefix}: {left!r} != {right!r}")


def _summarize_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Summarise tensor shapes and label counts for logs.

    Example:
        summary = _summarize_inputs(inputs)
    """
    if "heads" in inputs:
        return {
            f"head_{index}": {
                key: list(value.shape) if isinstance(value, np.ndarray) else str(value)
                for key, value in head.items()
                if key != "mid_to_index"
            }
            for index, head in enumerate(inputs["heads"])
        }
    return {
        key: (list(value.shape) if isinstance(value, np.ndarray) else str(value))
        for key, value in inputs.items()
    }


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    """Return ``{MovementId: count}``.

    Example:
        _class_counts(np.array([1, 1, 2]))      # {'1': 2, '2': 1}
    """
    values, counts = np.unique(np.asarray(labels), return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(values, counts)}


def _jsonify(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays to JSON-friendly values.

    Example:
        _jsonify({"f1": np.float32(0.9)})       # {"f1": 0.9}
    """
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonify(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    return value


def _load_json(path: Path) -> dict:
    """Read a UTF-8/UTF-8-BOM JSON file.

    Example:
        config = _load_json(MODELS_JSON)
    """
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _import_class(spec: str) -> type:
    """Import ``"module.sub:Class"``.

    Example:
        cls = _import_class("finetune.models.dxz_ft:MoEFinetuner")
    """
    module_name, separator, class_name = spec.partition(":")
    if not separator:
        raise ValueError(f"finetuner spec must be 'module:Class', got {spec!r}")
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def main(argv: list[str] | None = None) -> int:
    """Parse the CLI and fine-tune one or more models.

    Parameters:
        argv: Optional argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code (0 on success).

    Example:
        main(["--model", "dxz_seqonly", "--features", "features_new_user"])
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs="+", default=[], help="model id or weight/run path")
    parser.add_argument("--all", action="store_true", help="fine-tune every registered model")
    parser.add_argument("--features", default="features_new_user")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--class-weight", choices=["sqrt", "balanced", "none"], default="sqrt")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input-mode", choices=["auto", "parity", "direct"], default="auto")
    parser.add_argument("--backup-dir", default="weights_backup")
    parser.add_argument("--json-policy", choices=["none", "append", "replace"], default="none")
    parser.add_argument("--syf-alpha", type=float, default=300.0)
    parser.add_argument("--dxz-random-global", choices=["zeros", "real"], default="zeros")
    parser.add_argument("--dyc-angle", type=int, choices=[6, 9], default=6)
    parser.add_argument("--unfreeze-end", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--check-parity", action="store_true")
    parser.add_argument("--report-dir", default="finetune_reports")
    parser.add_argument(
        "--control-features",
        default="finetune/features",
        help="original-user evaluation folder (never trained on)",
    )
    parser.add_argument(
        "--control-max-drop",
        type=float,
        default=0.02,
        help="maximum allowed control macro-F1 drop",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args(argv)

    config = _load_json(MODELS_JSON)
    targets = list(config.get("models", {})) if args.all else args.model
    if not targets:
        parser.error("pass --model ID [ID ...] or --all")

    train = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch,
        val_ratio=args.val_ratio,
        label_smoothing=args.label_smoothing,
        class_weight=args.class_weight,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        unfreeze_end=args.unfreeze_end,
    )
    options = FinetuneOptions(
        features_dir=Path(args.features),
        syf_alpha=args.syf_alpha,
        dxz_random_global=args.dxz_random_global,
        dyc_angle=args.dyc_angle,
        unfreeze_end=args.unfreeze_end,
    )

    results: dict[str, Any] = {}
    for target in targets:
        print(f"\n===== {target} =====")
        try:
            results[str(target)] = adjust(
                target,
                args.features,
                train=train,
                options=options,
                input_mode=args.input_mode,
                backup_dir=args.backup_dir,
                json_policy=args.json_policy,
                dry_run=args.dry_run,
                save=not args.no_save,
                check_parity=args.check_parity,
                report_dir=args.report_dir,
                control_features=args.control_features,
                control_max_drop=args.control_max_drop,
            )
        except Exception as exc:  # noqa: BLE001 - CLI must report per-model
            if not args.continue_on_error:
                raise
            traceback.print_exc()
            results[str(target)] = {"error": f"{type(exc).__name__}: {exc}"}
    print("\n===== summary =====")
    print(json.dumps(_jsonify(results), ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
