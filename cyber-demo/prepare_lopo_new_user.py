#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the held-out LOPO test fold from ``data_new_user.csv`` for all five models.

The raw CSV stores one complete gesture per blank-line-separated block and the
ground-truth class in column ``MovementId``.  This script:

1. cleans the recording with the existing ``imu_pipeline`` scripts (resampling
   to 200 Hz only when needed; **no augmentation**, because test data must stay
   unenhanced);
2. runs ``sliding_window_features.py`` to produce the canonical 11-CSV feature
   directory (52 windows, one per blank-line group);
3. converts that single feature table into each of the five member models'
   native test-data format:

   * ``asdeep_fusion`` : 11-CSV feature directory (``predict_features.py``)
   * ``dxz_seqonly`` / ``dxz_random`` : ``seq (N,11,400)`` NPZ + per-window NPZ
   * ``dyc_a9``       : ``(N,400,6)`` windows + 9-channel raw sequence NPZ
   * ``lqc_tcnlstm``  : ``seq (N,20,400)`` + valid mask NPZ
   * ``syf_minirocket``: 11-CSV feature directory + 4-channel signal NPZ

Run from ``cyber-demo`` with the project environment::

    conda activate guanganzhiyi
    python prepare_lopo_new_user.py --input data_new_user.csv \\
        --out-dir lopo_new_user

The output folder is self-describing: ``manifest.json`` records counts, label
mapping and every generated file, and ``README.md`` documents how to feed each
model.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
PIPE = HERE / "imu_pipeline"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

import imu_common  # noqa: E402
import run_new_user_pipeline as pipeline  # noqa: E402
from finetune.contracts import FeatureContract  # noqa: E402
from finetune.source import FeatureCsvSource  # noqa: E402
from model_registry import LABELS  # noqa: E402

WINDOW = 400
FS = 200.0
DXZ_CHANNELS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "gyro_x", "gyro_y", "gyro_z",
    "lin_acc_mag", "gyro_mag", "axis_proj",
    "jerk_mag", "gyro_rate_mag",
]


def note(text: str) -> None:
    """Print one indented progress line.

    Parameters:
        text: Message to display.

    Returns:
        None.

    Example:
        note("features written")
    """
    print(f"  - {text}")


def copy_feature_tables(src_dir: Path, dst_dir: Path) -> list[str]:
    """Copy every feature CSV from ``src_dir`` into ``dst_dir``.

    Parameters:
        src_dir: Generated ``sliding_window_features`` output folder.
        dst_dir: Destination folder for one model.

    Returns:
        Sorted list of copied filenames.

    Example:
        files = copy_feature_tables(features_dir, out / "asdeep" / "features")
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for path in sorted(src_dir.glob("*.csv")):
        shutil.copy2(path, dst_dir / path.name)
        copied.append(path.name)
    if len(copied) != 11:
        raise RuntimeError(f"expected 11 feature CSVs in {src_dir}, got {len(copied)}")
    return copied


def prepare_clean_and_features(
    input_csv: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    seed: int,
    target_fs: float,
    stretch_ratio: float,
    keep_outliers: bool,
) -> tuple[Path, Path]:
    """Resample (if needed), clean and extract features without augmentation.

    Parameters:
        input_csv: Blank-line-grouped raw recording with ``MovementId`` labels.
        out_dir: Test-data output root.
        work_dir: Scratch folder for cleaning reports and figures.
        seed: Windowing random seed.
        target_fs: Target sampling rate (200 Hz).
        stretch_ratio: Share of groups stretched onto the 2 s grid.
        keep_outliers: Keep duration/gyro outlier groups (test data should not
            silently lose a class).

    Returns:
        ``(cleaned_csv, features_dir)`` paths.

    Example:
        cleaned, features = prepare_clean_and_features(
            Path("data_new_user.csv"), Path("lopo_new_user"),
            Path("lopo_new_user/_work"), seed=0, target_fs=200.0,
            stretch_ratio=1.0, keep_outliers=True,
        )
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    source_fs = pipeline.detect_source_fs(input_csv)
    note(f"source rate {source_fs:.1f} Hz")
    if source_fs < target_fs * 0.98:
        resampled = work_dir / "resampled_new_user.csv"
        if pipeline.resample_to_fs(input_csv, resampled, target_fs) is None:
            raise RuntimeError("resampling to 200 Hz failed")
        pipeline_src = resampled
    else:
        note("source rate already >= 196 Hz; resampling skipped")
        pipeline_src = input_csv

    cleaned = out_dir / "cleaned_new_user.csv"
    report_stem = work_dir / "cleaning"
    if not pipeline.run_cleaning(
        pipeline_src,
        cleaned,
        report_stem,
        group=None,
        force_keep_outliers=keep_outliers,
    ):
        raise RuntimeError("clean_imu failed")

    features_dir = out_dir / "features"
    if not pipeline.run_features(
        cleaned,
        features_dir,
        stretch_ratio=stretch_ratio,
        seed=seed,
    ):
        raise RuntimeError("sliding_window_features failed")
    return cleaned, features_dir


def load_feature_source(features_dir: Path) -> FeatureCsvSource:
    """Load the generated feature folder through the project feature contract.

    Parameters:
        features_dir: Folder produced by ``sliding_window_features``.

    Returns:
        Loaded ``WindowSource`` from ``FeatureCsvSource``.

    Example:
        source = load_feature_source(Path("lopo_new_user/features"))
        source.raw.shape                      # (52, 400, 6)
    """
    contract_path = HERE / "feature_contract.json"
    contract = FeatureContract.load(contract_path)
    source = FeatureCsvSource(features_dir, contract).load()
    if len(source.labels) == 0:
        raise RuntimeError("feature source is empty")
    return source


def cleaned_group_info(cleaned_csv: Path) -> tuple[list[int], list[int]]:
    """Read per-group labels and row counts in file order.

    Parameters:
        cleaned_csv: Cleaned blank-line-grouped CSV.

    Returns:
        ``(movement_ids, row_counts)``.

    Example:
        mids, rows = cleaned_group_info(Path("lopo_new_user/cleaned_new_user.csv"))
    """
    groups = imu_common.load_groups(str(cleaned_csv))
    if not groups:
        raise RuntimeError(f"no groups found in {cleaned_csv}")
    mids = [int(mid) for _gid, mid, _rid, _sub in groups]
    rows = [int(len(sub)) for _gid, _mid, _rid, sub in groups]
    return mids, rows


def write_shared_arrays(out_dir: Path, source) -> dict:
    """Write the canonical model-agnostic windows used by all adapters.

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.

    Returns:
        Shape summary dictionary for the manifest.

    Example:
        info = write_shared_arrays(Path("lopo_new_user"), source)
    """
    raw = source.raw.astype(np.float32)               # (N, 400, 6) m/s^2, rad/s
    labels = source.labels.astype(np.int64)
    angles = None if source.angles_deg is None else source.angles_deg.astype(np.float32)
    active = np.asarray(source.masks.get("active"), dtype=np.float32)
    loss = np.asarray(source.masks.get("loss"), dtype=np.float32)
    valid = loss < 0.5
    path = out_dir / "windows_400x6.npz"
    payload = {
        "windows": raw,
        "labels": labels,
        "movement_id": labels,
        "group_id": np.arange(1, len(labels) + 1, dtype=np.int64),
        "active_mask": active,
        "loss_mask": loss,
        "valid": valid,
        "fs": np.float64(FS),
    }
    if angles is not None:
        payload["angles_deg"] = angles
    np.savez_compressed(path, **payload)
    return {
        "file": path.name,
        "windows_shape": list(raw.shape),
        "angles_shape": None if angles is None else list(angles.shape),
        "keys": sorted(payload),
    }


def write_asdeep(out_dir: Path, features_dir: Path) -> dict:
    """Prepare asdeep's feature-table test data.

    Parameters:
        out_dir: Test-data root.
        features_dir: Canonical 11-CSV feature folder.

    Returns:
        Manifest entry for ``asdeep_fusion``.

    Example:
        entry = write_asdeep(Path("lopo_new_user"), Path("lopo_new_user/features"))
    """
    dst = out_dir / "asdeep" / "features"
    files = copy_feature_tables(features_dir, dst)
    return {
        "model_ids": ["asdeep_fusion"],
        "features_dir": str(dst.relative_to(out_dir)),
        "files": files,
        "note": "consumed directly by imu_gesture.predict_features --features",
    }


def write_dxz(out_dir: Path, source, cleaned_csv: Path) -> dict:
    """Prepare dxz's 11-channel sequence NPZ and per-window NPZ test data.

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.
        cleaned_csv: Cleaned raw CSV for group row counts.

    Returns:
        Manifest entry for the two dxz checkpoints.

    Example:
        entry = write_dxz(Path("lopo_new_user"), source, cleaned)
    """
    model_dir = out_dir / "dxz"
    files = copy_feature_tables(out_dir / "features", model_dir / "features")

    seq = np.stack([source.channels[name] for name in DXZ_CHANNELS], axis=1)
    seq = seq.astype(np.float32)                      # (N, 11, 400)
    labels = source.labels.astype(np.int64)
    np.savez_compressed(
        model_dir / "new_user_windows.npz",
        seq=seq,
        movement_id=labels,
        channels=np.asarray(DXZ_CHANNELS),
    )

    mrows, row_counts = cleaned_group_info(cleaned_csv)
    if mrows != labels.tolist():
        raise RuntimeError("cleaned groups and feature rows are out of order")

    npz_dir = model_dir / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    active = np.asarray(source.masks.get("active"), dtype=np.float32)
    lines = ["group_id,movement_id,rows,active_fraction,npz"]
    for i, mid in enumerate(labels.tolist()):
        gid = i + 1
        name = f"new_user_g{gid:02d}_movement_{mid}.npz"
        np.savez_compressed(
            npz_dir / name,
            seq=seq[i],
            movement_id=np.int64(mid),
            channels=np.asarray(DXZ_CHANNELS),
        )
        lines.append(
            f"{gid},{mid},{row_counts[i]},{float(active[i].mean()):.4f},{name}"
        )
    (model_dir / "windows.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "model_ids": ["dxz_seqonly", "dxz_random"],
        "features_dir": str((model_dir / "features").relative_to(out_dir)),
        "files": files + ["new_user_windows.npz", "npz/", "windows.csv"],
        "windows_shape": list(seq.shape),
        "channel_order": DXZ_CHANNELS,
        "note": "infer.py --data points at dxz/features; adapter parity uses new_user_windows.npz",
    }


def write_dyc(out_dir: Path, source, cleaned_csv: Path) -> dict:
    """Prepare dyc's 400x6 windows and raw 9-channel sequence test data.

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.
        cleaned_csv: Cleaned raw CSV.

    Returns:
        Manifest entry for ``dyc_a9``.

    Example:
        entry = write_dyc(Path("lopo_new_user"), source, cleaned)
    """
    model_dir = out_dir / "dyc"
    model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cleaned_csv, model_dir / "cleaned_new_user.csv")

    raw = source.raw.astype(np.float32)               # m/s^2 + rad/s
    labels = source.labels.astype(np.int64)
    np.savez_compressed(
        model_dir / "new_user_windows.npz",
        windows=raw,
        movement_id=labels,
        fs=np.float64(FS),
    )

    # Same 9-channel construction as dyc engine._featurize for 9-ch heads:
    # 6-axis raw window + gyro-integrated relative attitude angle (degrees).
    gyro = raw[:, :, 3:6].astype(np.float64)
    ang = np.degrees(np.cumsum(gyro * (1.0 / FS), axis=1))
    ang = ang - ang[:, :1, :]
    seq9 = np.concatenate([raw.astype(np.float64), ang], axis=2)
    seq9 = seq9.transpose(0, 2, 1).astype(np.float32)  # (N, 9, 400)
    channels9 = [
        "acc_x_ms2", "acc_y_ms2", "acc_z_ms2",
        "gyro_x_rads", "gyro_y_rads", "gyro_z_rads",
        "angle_rel_x_deg", "angle_rel_y_deg", "angle_rel_z_deg",
    ]
    np.savez_compressed(
        model_dir / "new_user_seq9ch_raw.npz",
        seq=seq9,
        movement_id=labels,
        channels=np.asarray(channels9),
    )
    return {
        "model_ids": ["dyc_a9"],
        "files": [
            "cleaned_new_user.csv",
            "new_user_windows.npz",
            "new_user_seq9ch_raw.npz",
        ],
        "windows_shape": list(raw.shape),
        "seq9_shape": list(seq9.shape),
        "channel_order_9ch": channels9,
        "note": "engine/adapter expect (400,6) m/s^2+rad/s windows; 9-ch NPZ is pre-normalization",
    }


def write_lqc(out_dir: Path, source) -> dict:
    """Prepare lqc's 20-channel sequence NPZ (adapter parity recipe).

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.

    Returns:
        Manifest entry for ``lqc_tcnlstm``.

    Example:
        entry = write_lqc(Path("lopo_new_user"), source)
    """
    import lqc_adapter

    model_dir = out_dir / "lqc"
    model_dir.mkdir(parents=True, exist_ok=True)
    seq_parts = [
        lqc_adapter.sequence_from_window(source.raw[i])  # (400, 20)
        for i in range(len(source))
    ]
    seq = np.stack(seq_parts, axis=0).transpose(0, 2, 1).astype(np.float32)
    labels = source.labels.astype(np.int64)
    valid = (np.asarray(source.masks.get("loss"), dtype=np.float32) < 0.5)
    np.savez_compressed(
        model_dir / "new_user_seq20ch.npz",
        seq=seq,
        valid=valid,
        labels=labels,
        movement_id=labels,
        channels=np.asarray(lqc_adapter.CHANNELS),
    )
    return {
        "model_ids": ["lqc_tcnlstm"],
        "files": ["new_user_seq20ch.npz"],
        "seq_shape": list(seq.shape),
        "valid_shape": list(valid.shape),
        "channel_order": list(lqc_adapter.CHANNELS),
        "note": "raw 20 channels before norm_stats.npz standardization; adapter does that internally",
    }


def write_syf(out_dir: Path, source, model_path: Path) -> dict:
    """Prepare syf's feature folder and 4-channel signal NPZ.

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.
        model_path: ``syf/minirocket_selected/models/minirocket.joblib``.

    Returns:
        Manifest entry for ``syf_minirocket``.

    Example:
        entry = write_syf(out_dir, source, HERE / "syf/minirocket_selected/models/minirocket.joblib")
    """
    import joblib

    import syf_adapter

    model_dir = out_dir / "syf"
    files = copy_feature_tables(out_dir / "features", model_dir / "features")

    code_dir = model_path.parent.parent / "code"
    if str(code_dir) not in sys.path:
        sys.path.append(str(code_dir))
    for module_name in ("model", "data"):
        if module_name not in sys.modules:
            syf_adapter._load_module(module_name, code_dir / f"{module_name}.py")
    bundle = joblib.load(model_path)
    channels = list(bundle["config"]["channels"])

    raw = source.raw.astype(np.float32)
    signals = np.stack(
        [
            np.stack(
                [syf_adapter.signals_from_window(raw[i])[name] for name in channels],
                axis=0,
            )
            for i in range(len(raw))
        ],
        axis=0,
    ).astype(np.float32)                              # (N, C, 400)
    labels = source.labels.astype(np.int64)
    active = np.asarray(source.masks.get("active"), dtype=np.float32)
    loss = np.asarray(source.masks.get("loss"), dtype=np.float32)
    np.savez_compressed(
        model_dir / "new_user_signals4ch.npz",
        signals=signals,
        channels=np.asarray(channels),
        labels=labels,
        movement_id=labels,
        active_mask=active,
        loss_mask=loss,
    )
    return {
        "model_ids": ["syf_minirocket"],
        "features_dir": str((model_dir / "features").relative_to(out_dir)),
        "files": files + ["new_user_signals4ch.npz"],
        "signals_shape": list(signals.shape),
        "channel_order": channels,
        "note": "predict.py --features-dir points at syf/features; adapter parity uses signals NPZ",
    }


def validate_outputs(
    out_dir: Path,
    source,
    cleaned_csv: Path,
    entries: dict,
) -> dict:
    """Re-read every generated artifact and verify shapes, labels and finiteness.

    Parameters:
        out_dir: Test-data root.
        source: Loaded ``WindowSource``.
        cleaned_csv: Cleaned raw CSV.
        entries: Per-model manifest entries.

    Returns:
        Validation summary with counts and per-file status.

    Example:
        checks = validate_outputs(out_dir, source, cleaned, entries)
    """
    labels = source.labels.astype(np.int64).tolist()
    mids, _rows = cleaned_group_info(cleaned_csv)
    if mids != labels:
        raise RuntimeError("feature-table MovementId order does not match cleaned groups")
    if not np.isfinite(source.raw).all():
        raise RuntimeError("canonical windows contain NaN/Inf")

    expected = np.asarray(labels, dtype=np.int64)
    status: dict[str, bool] = {}

    shared = np.load(out_dir / "windows_400x6.npz", allow_pickle=False)
    status["windows_400x6.npz"] = (
        shared["windows"].shape == (len(labels), WINDOW, 6)
        and np.array_equal(shared["movement_id"], expected)
        and np.array_equal(shared["group_id"], np.arange(1, len(labels) + 1))
        and bool(np.isfinite(shared["windows"]).all())
    )

    dxz = np.load(out_dir / "dxz" / "new_user_windows.npz", allow_pickle=False)
    status["dxz/new_user_windows.npz"] = (
        dxz["seq"].shape == (len(labels), 11, WINDOW)
        and np.array_equal(dxz["movement_id"], expected)
        and bool(np.isfinite(dxz["seq"]).all())
    )

    dyc = np.load(out_dir / "dyc" / "new_user_seq9ch_raw.npz", allow_pickle=False)
    status["dyc/new_user_seq9ch_raw.npz"] = (
        dyc["seq"].shape == (len(labels), 9, WINDOW)
        and np.array_equal(dyc["movement_id"], expected)
        and bool(np.isfinite(dyc["seq"]).all())
    )

    lqc = np.load(out_dir / "lqc" / "new_user_seq20ch.npz", allow_pickle=False)
    status["lqc/new_user_seq20ch.npz"] = (
        lqc["seq"].shape == (len(labels), 20, WINDOW)
        and np.array_equal(lqc["labels"], expected)
        and bool(np.isfinite(lqc["seq"]).all())
    )

    syf = np.load(out_dir / "syf" / "new_user_signals4ch.npz", allow_pickle=False)
    status["syf/new_user_signals4ch.npz"] = (
        syf["signals"].shape[0] == len(labels)
        and syf["signals"].shape[2] == WINDOW
        and np.array_equal(syf["labels"], expected)
        and bool(np.isfinite(syf["signals"]).all())
    )

    for name, ok in status.items():
        if not ok:
            raise RuntimeError(f"validation failed for {name}")
    counts = Counter(labels)
    return {
        "all_ok": all(status.values()),
        "files": status,
        "class_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        "n_windows": len(labels),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed namespace.

    Example:
        args = parse_args()
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data_new_user.csv", help="raw recording CSV")
    parser.add_argument("--out-dir", default="lopo_new_user", help="output test-data folder")
    parser.add_argument("--work-dir", default=None, help="scratch folder (default <out>/_work)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-fs", type=float, default=FS)
    parser.add_argument("--stretch-ratio", type=float, default=1.0)
    parser.add_argument(
        "--drop-outliers",
        action="store_true",
        help="drop duration/gyro outlier groups instead of keeping them",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="remove an existing --out-dir before generating",
    )
    return parser.parse_args()


def main() -> int:
    """Generate per-model LOPO test data and write manifest.json.

    Returns:
        Process exit code.

    Example:
        raise SystemExit(main())
    """
    args = parse_args()
    input_csv = Path(args.input)
    if not input_csv.is_absolute():
        input_csv = (HERE / input_csv)
    if not input_csv.is_file():
        print(f"input CSV not found: {input_csv}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = HERE / out_dir
    if out_dir.exists():
        if not args.overwrite:
            print(f"output folder already exists: {out_dir} (use --overwrite)", file=sys.stderr)
            return 2
        shutil.rmtree(out_dir)
    work_dir = Path(args.work_dir) if args.work_dir else out_dir / "_work"
    if not work_dir.is_absolute():
        work_dir = HERE / work_dir

    print("=" * 72)
    print("prepare LOPO new-user test data (no augmentation)")
    print("=" * 72)
    cleaned_csv, features_dir = prepare_clean_and_features(
        input_csv,
        out_dir,
        work_dir,
        seed=args.seed,
        target_fs=args.target_fs,
        stretch_ratio=args.stretch_ratio,
        keep_outliers=not args.drop_outliers,
    )

    print("\n" + "=" * 72)
    print("build model-specific test data")
    print("=" * 72)
    source = load_feature_source(features_dir)
    note(f"features: {len(source.labels)} windows, raw={source.raw.shape}")
    shared_info = write_shared_arrays(out_dir, source)
    entries = {
        "asdeep_fusion": write_asdeep(out_dir, features_dir),
        "dxz": write_dxz(out_dir, source, cleaned_csv),
        "dyc_a9": write_dyc(out_dir, source, cleaned_csv),
        "lqc_tcnlstm": write_lqc(out_dir, source),
        "syf_minirocket": write_syf(
            out_dir,
            source,
            HERE / "syf" / "minirocket_selected" / "models" / "minirocket.joblib",
        ),
    }
    checks = validate_outputs(out_dir, source, cleaned_csv, entries)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "purpose": "leave-one-person-out held-out test fold from data_new_user.csv",
        "input_csv": str(input_csv),
        "cleaned_csv": "cleaned_new_user.csv",
        "features_dir": "features",
        "window": {"samples": WINDOW, "fs_hz": FS, "seconds": 2.0},
        "units": {
            "canonical_windows": "lin_acc m/s^2, gyro rad/s",
            "features_csv": "lin_acc g, gyro deg/s, angle_rel deg",
        },
        "labels": {str(i): LABELS[i - 1] for i in range(1, 11)},
        "n_windows": checks["n_windows"],
        "class_counts": checks["class_counts"],
        "shared": shared_info,
        "models": entries,
        "checks": checks,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print("done")
    print("=" * 72)
    note(f"output: {out_dir}")
    note(f"manifest: {manifest_path.name}")
    note(f"windows: {checks['n_windows']}")
    note("class counts: " + ", ".join(
        f"{k}:{v}" for k, v in checks["class_counts"].items()
    ))
    note("validation: " + ("OK" if checks["all_ok"] else "FAILED"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
