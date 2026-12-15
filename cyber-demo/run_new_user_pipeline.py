#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-shot pipeline for a brand-new user's small recording (``data_new_user.csv``).

Run it from the ``cyber-demo`` directory with the ``guanganzhiyi`` env:

    conda activate guanganzhiyi
    python run_new_user_pipeline.py
    python run_new_user_pipeline.py --input data_new_user.csv --dry-run

What it does (each stage only *calls* the existing ``imu_pipeline`` scripts;
their source is never edited):

    0.  sanity    : blank-line groups / rows / sample-rate overview
    1.  resample  : upsample every group onto a uniform 200 Hz grid
    2.  diagnose  : ``diagnose_flip.FlipDiagnoser`` (read-only, --no-ask)
    3.  clean     : ``clean_imu.main()`` with a CONFIG patched at runtime
    4.  decide    : pick an augmentation plan from the *cleaned* group counts
    5.  augment   : ``augment_imu`` conversions reused (only if step 4 decided)
    6.  features  : ``sliding_window_features`` run() -> ``features_new_user/``

The output folder is ``./features_new_user`` and its 11 CSV files have exactly
the same layout as ``imu_pipeline/features`` (see FEATURES_GUIDE.md):
header ``MovementId,<features>``, one window per row, a blank line after every
record, CRLF line endings, ``%.6g`` floats - because step 6 reuses the very same
``BlockCsvWriter`` / ``run()`` of ``sliding_window_features.py``.

Why every group is upsampled to 200 Hz
---------------------------------------
``sliding_window_features`` hardcodes a 2 s @ 200 Hz grid (400 points) and the
reference dataset was recorded at ~202.8 Hz.  A WT901 can be configured for
100 Hz, and this new-user capture is exactly that (about 200 rows per 2 s
gesture).  Feeding 100 Hz data straight in would leave every group at half the
reference resolution: ``jerk`` / ``gyro_rate`` get computed on a 2x-interpolated
staircase and all spectral / stage features shift away from the training
distribution.  So each group is first placed on a real 200 Hz grid.

The interpolation uses the *row index* time axis, not the timestamps: BLE
packet-arrival stamps put ~74% of consecutive samples under 0.1 ms apart, so
they cannot serve as a sampling clock.

Why augmentation is decided from the *cleaned* data
---------------------------------------------------
``clean_imu.py`` and ``diagnose_flip.py`` may drop whole groups (too short / too
long / lossy / gyro-shake / wear-flip).  A new user has only 3-5 groups per
MovementId, so losing one is 20-33% of a class; the plan must be built on what
actually survived, not on the raw file.
"""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PIPE = HERE / "imu_pipeline"
if not PIPE.is_dir():
    sys.exit(f"找不到 imu_pipeline 目录: {PIPE}")

# The pipeline scripts import each other by bare module name (``imu_common``,
# ``gravity_removal`` ...), so their folder must lead sys.path.
sys.path.insert(0, str(PIPE))

import imu_common  # noqa: E402

# ---------------------------------------------------------------------------
# Tunables (CLI overrides below).  Kept in one place on purpose.
# ---------------------------------------------------------------------------
CONFIG = {
    "input": str(HERE / "data_new_user.csv"),
    "out_dir": str(HERE / "features_new_user"),
    "work_dir": str(HERE / "new_user_work"),   # cleaned CSV, report, figures

    # A class with fewer groups than this gets augmented.
    "target_groups": 8,
    # Extra copies per source group (clamped).  Small data needs many copies,
    # but past ~6 the same few gestures are resampled to death.
    "min_copies": 2,
    "max_copies": 6,
    # Below this many raw groups a class is too small to learn anything from;
    # warn loudly (but do not skip: the user may only have this much data).
    "warn_below_groups": 3,
    # Augmentation methods allowed for a tiny, already-cleaned dataset.
    # ``stretch``/``biasdrift`` are the two that add genuinely new time-scale /
    # drift variety for a new wearer; ``yaw`` presupposes valid Angle columns.
    "methods": ["jitter", "scale", "yaw", "stretch", "biasdrift"],

    "seed": 0,
    # Target sampling rate of the feature grid.  Do not change: the reference
    # features/ folder and every trained model assume 2 s @ 200 Hz.
    "target_fs": 200.0,
    # Sliding-window policy for the final feature extraction.  With few groups,
    # stretching every group onto the 2 s grid keeps the whole gesture instead
    # of zero-padding half of a short window.
    "stretch_ratio": 1.0,
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def banner(text: str) -> None:
    """Print a stage header so a long log stays readable.

    Example:
        banner("2/6 diagnose_flip")
    """
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)


def note(text: str) -> None:
    """Print one indented remark under the current stage header."""
    print(f"  - {text}")


def fail(stage: str, exc: BaseException) -> None:
    """Print a stage failure with its type and message instead of raising.

    The pipeline is meant to run unattended on a tiny new-user file, so a
    failure is reported and turned into a non-zero exit code by the caller; it
    is never re-raised (a traceback would only bury the message).

    Parameters:
        stage: Human-readable stage name, e.g. ``"5/6 数据增强"``.
        exc: The caught exception.

    Returns:
        None. The error is printed to stderr.

    Example:
        try:
            ...
        except Exception as exc:            # noqa: BLE001
            fail("5/6 数据增强", exc)
    """
    print(f"\n[失败] {stage}: {type(exc).__name__}: {exc}", file=sys.stderr)


def header_columns(csv_path: Path) -> list[str]:
    """Read only the header line of a blank-line-grouped CSV.

    Parameters:
        csv_path: File whose first line is the column header.

    Returns:
        Stripped column names.

    Example:
        header_columns(Path("data_new_user.csv"))[0]  # 'Timestamp'
    """
    return [c.strip() for c in pd.read_csv(csv_path, nrows=0,
                                           encoding="utf-8-sig").columns]


def count_groups_by_id(csv_path: Path) -> dict[int, int]:
    """Count blank-line groups per ``MovementId`` without loading the data.

    Uses the pipeline's own splitter, so the result matches what every later
    stage will see (groups of at least ``imu_common.MIN_GROUP_ROWS`` rows).

    Parameters:
        csv_path: Blank-line-grouped CSV.

    Returns:
        ``{MovementId: n_groups}``; empty when the file cannot be split into
        groups (empty / header-only file), in which case the error is printed.

    Example:
        count_groups_by_id(Path("cleaned_new_user.csv"))   # {1: 4, 2: 3, ...}
    """
    try:
        groups = imu_common.load_groups(str(csv_path))
    except Exception as exc:                    # noqa: BLE001
        fail("0/6 数据概览", exc)
        return {}
    counts: dict[int, int] = {}
    for _gid, mid, _rid, _sub in groups:
        counts[int(mid)] = counts.get(int(mid), 0) + 1
    return dict(sorted(counts.items()))


def print_group_table(counts: dict[int, int], title: str) -> None:
    """Print a ``MovementId -> groups`` table.

    Example:
        print_group_table({1: 4, 2: 3}, "清洗后")
    """
    print(f"\n{title}:")
    print(f"{'MovementId':>12}{'组数':>8}")
    print("-" * 20)
    for mid, n in counts.items():
        print(f"{mid:>12}{n:>8}")
    print("-" * 20)
    print(f"{'合计':>12}{sum(counts.values()):>8}")


# ---------------------------------------------------------------------------
# Stage 1: resample every group onto a uniform 200 Hz grid
# ---------------------------------------------------------------------------
def detect_source_fs(csv_path: Path) -> float:
    """Estimate the device output rate from the blank-line groups.

    Uses ``(rows - 1) / span`` per group and takes the median, i.e. the same
    "rows per elapsed second" idea as ``clean_imu.estimate_reference_rate``.
    ``1/median(dt)`` is deliberately not used: BLE packet stamps make most
    consecutive intervals shorter than 0.1 ms and would report ~20 kHz.

    Parameters:
        csv_path: Blank-line-grouped CSV.

    Returns:
        Sampling rate in Hz, or ``200.0`` when it cannot be measured.

    Example:
        detect_source_fs(Path("data_new_user.csv"))   # 100.94
    """
    try:
        groups = imu_common.load_groups(str(csv_path))
    except Exception as exc:                    # noqa: BLE001
        fail("0/6 数据概览", exc)
        return 200.0
    rates = []
    for _gid, _mid, _rid, sub in groups:
        t = sub["t_sec"].to_numpy(float)
        span = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        if span > 0:
            rates.append((len(t) - 1) / span)
    return float(np.median(rates)) if rates else 200.0


def _interp_group(frame: pd.DataFrame, header: list[str], target_fs: float
                  ) -> tuple[list[list[str]], int]:
    """Upsample one blank-line group and return it as CSV string cells.

    The source clock is rebuilt from the row index (``linspace(0, span, n)``)
    because the BLE timestamps are packet arrivals, not sample times.  Angles
    are unwrapped before interpolation so a +-180 deg jump is never averaged
    into 0.  ``ProgramRuntime(s)`` / ``Timestamp`` are regenerated on the new
    grid; every other string column is copied from the group's first row.

    Parameters:
        frame: The group as a DataFrame with the file's original columns.
        header: Column order of the file.
        target_fs: Destination sampling rate in Hz.

    Returns:
        ``(rows, n_out)`` - the resampled cells and the row count.

    Example:
        rows, n = _interp_group(group_frame, header, 200.0)
    """
    n_src = len(frame)
    runtime_col = "ProgramRuntime(s)"
    has_runtime = runtime_col in header
    if has_runtime:
        t_src = pd.to_numeric(frame[runtime_col], errors="coerce") \
            .to_numpy(float)
    else:
        t_src = np.arange(n_src, dtype=float)
    span = float(t_src[-1] - t_src[0]) if n_src > 1 else 0.0
    if not np.isfinite(span) or span <= 0:
        span = (n_src - 1) / target_fs

    n_out = max(int(round(span * target_fs)) + 1, 2)
    t_out = np.arange(n_out, dtype=float) / target_fs
    # Index-based uniform axis: the only clock the BLE stamps can support.
    base = np.linspace(0.0, span, n_src) if n_src > 1 else np.zeros(1)

    angle_cols = set(imu_common.ANGLE_COLS)
    values: dict[str, np.ndarray] = {}
    for col in imu_common.ALL_COLS:
        if col not in header:
            continue
        v = pd.to_numeric(frame[col], errors="coerce").to_numpy(float)
        if not np.isfinite(v).all():
            v = pd.Series(v).interpolate(limit_direction="both").to_numpy(float)
        if col in angle_cols and len(v) > 1:
            v = np.unwrap(v, period=360.0)
        values[col] = np.interp(t_out, base, v) if n_src > 1 \
            else np.full(n_out, v[0])

    # Regenerate absolute timestamps when they parse; otherwise reuse the
    # nearest source row's string (Timestamp is never used downstream, the
    # pipeline always prefers ProgramRuntime(s)).
    stamps: list[str] | None = None
    if "Timestamp" in header:
        parsed = pd.to_datetime(frame["Timestamp"], errors="coerce")
        if parsed.notna().all() and n_src > 1:
            ns = parsed.to_numpy(dtype="datetime64[ns]").astype(np.int64)
            interp = np.interp(t_out, base, ns.astype(float)).astype(np.int64)
            stamps = [pd.Timestamp(int(x)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                      for x in interp]
        else:
            raw = frame["Timestamp"].astype(str).tolist()
            idx = np.interp(t_out, base, np.arange(n_src)).round().astype(int)
            stamps = [raw[min(int(i), n_src - 1)] for i in idx]

    first = frame.iloc[0]
    runtime0 = float(t_src[0]) if has_runtime else 0.0
    signal_cols = set(imu_common.ALL_COLS)

    rows: list[list[str]] = []
    for k in range(n_out):
        row: list[str] = []
        for col in header:
            if col == runtime_col:
                row.append(f"{runtime0 + t_out[k]:.6f}")
            elif col == "Timestamp" and stamps is not None:
                row.append(stamps[k])
            elif col in signal_cols:
                row.append(f"{values[col][k]:.6f}")
            elif col == "MovementId":
                row.append(str(int(pd.to_numeric(first[col], errors="coerce"))))
            else:
                row.append(str(first[col]).strip())
        rows.append(row)
    return rows, n_out


def resample_to_fs(src: Path, dst: Path, target_fs: float) -> float | None:
    """Rewrite every group of ``src`` onto a uniform ``target_fs`` grid.

    The blank-line grouping and the exact column order are preserved, so the
    result can be handed straight to ``clean_imu`` / ``augment_imu`` /
    ``sliding_window_features``.

    Parameters:
        src: Blank-line-grouped input CSV (any native rate).
        dst: Destination CSV.
        target_fs: Destination sampling rate in Hz.

    Returns:
        The detected source rate in Hz, or ``None`` on failure (printed).

    Example:
        fs = resample_to_fs(raw, work / "resampled.csv", 200.0)   # 100.94
    """
    src_fs = detect_source_fs(src)
    try:
        header = header_columns(src)
        blocks = []
        n_before = n_after = 0
        for _gid, rows in imu_common.read_raw_groups(str(src)):
            frame = pd.DataFrame(rows, columns=header)
            n_before += len(frame)
            out_rows, n_out = _interp_group(frame, header, target_fs)
            blocks.append(out_rows)
            n_after += n_out
    except Exception as exc:                    # noqa: BLE001
        fail("1/6 插帧到 200 Hz", exc)
        return None

    try:
        with open(dst, "w", newline="", encoding="utf-8") as handle:
            handle.write(",".join(header) + "\n")
            for block in blocks:
                for row in block:
                    handle.write(",".join(row) + "\n")
                handle.write("\n")
    except Exception as exc:                    # noqa: BLE001
        fail("1/6 插帧到 200 Hz", exc)
        return None

    dst_fs = detect_source_fs(dst)
    note(f"源采样率 {src_fs:.1f} Hz → {dst_fs:.1f} Hz"
         f"（{len(blocks)} 组，{n_before} → {n_after} 行）")
    return src_fs


# ---------------------------------------------------------------------------
# Stage 2: wearing-error diagnosis (read-only)
# ---------------------------------------------------------------------------
def run_diagnosis(csv_path: Path) -> dict:
    """Run ``diagnose_flip`` and return its structured result.

    ``diagnose_flip.py`` itself only prints; this is the reusable API the
    module documents (``FlipDiagnoser.analyse()``) and it never writes a file.

    Parameters:
        csv_path: Raw (or merged) CSV to diagnose.

    Returns:
        The ``analyse()`` dictionary: ``status``, ``wear_flip_groups``, ...

    Example:
        res = run_diagnosis(Path("data_new_user.csv"))
        res["status"]        # 'normal'
    """
    from diagnose_flip import FlipDiagnoser

    detector = FlipDiagnoser(str(csv_path))
    result = detector.analyse()
    print()
    print(detector.report())
    return result


# ---------------------------------------------------------------------------
# Stage 3: cleaning through clean_imu.main()
# ---------------------------------------------------------------------------
def run_cleaning(src: Path, dst: Path, report_stem: Path, *, group: int | None,
                 force_keep_outliers: bool) -> bool:
    """Invoke ``clean_imu.main()`` with a CONFIG patched at runtime.

    ``clean_imu`` has no library entry point: its ``main()`` reads argparse and
    writes whatever ``CONFIG['io']`` says.  To drive it without editing source
    we temporarily swap the *module-level* ``CONFIG`` for a deep-patched copy,
    clear ``sys.argv`` for the call and restore both afterwards.

    Parameters:
        src: Input CSV (raw / merged).
        dst: Output cleaned CSV.
        report_stem: Path stem; ``<stem>_report.json`` / ``<stem>_steps.png``
            / ``<stem>_rejected.csv`` are written next to it.
        group: Optional single ``MovementId`` filter (passed as ``--group``).
        force_keep_outliers: When True, duration/gyro outliers only warn
            (``action="keep"``) instead of dropping groups - with 3-5 groups a
            class dropping one is a 20-33% loss, so the default is warn-only.

    Returns:
        True when ``clean_imu`` finished and wrote the output CSV, False when
        it failed (the error is printed, never raised).

    Example:
        ok = run_cleaning(raw, out / "cleaned_new_user.csv", out / "cleaning",
                          group=None, force_keep_outliers=True)
    """
    import copy
    import clean_imu

    cfg = copy.deepcopy(clean_imu.CONFIG)
    cfg["io"]["input_csv"] = str(src)
    cfg["io"]["output_csv"] = str(dst)
    cfg["io"]["report_json"] = f"{report_stem}_report.json"
    cfg["io"]["figure_png"] = f"{report_stem}_steps.png"
    cfg["io"]["figure_group_id"] = 1
    cfg["io"]["save_csv"] = True
    if force_keep_outliers:
        cfg["pre_clean"]["duration"]["action"] = "keep"
        cfg["pre_clean"]["gyro_shake"]["action"] = "keep"

    argv = ["clean_imu.py", "--path", str(src), "--out", str(dst)]
    if group is not None:
        argv += ["--group", str(group)]

    saved_cfg, saved_argv = clean_imu.CONFIG, sys.argv
    clean_imu.CONFIG, sys.argv = cfg, argv
    try:
        clean_imu.main()
    except (Exception, SystemExit) as exc:      # noqa: BLE001
        # SystemExit too: clean_imu's argparse calls parser.error() on bad args.
        fail("3/6 清洗 clean_imu", exc)
        return False
    finally:
        clean_imu.CONFIG, sys.argv = saved_cfg, saved_argv
    if not Path(dst).is_file():
        fail("3/6 清洗 clean_imu", FileNotFoundError(f"未生成 {dst}"))
        return False
    return True


# ---------------------------------------------------------------------------
# Stage 4: augmentation policy
# ---------------------------------------------------------------------------
def plan_augmentation(counts: dict[int, int], cfg: dict) -> dict[int, int]:
    """Decide how many augmented copies each source group receives.

    Policy (documented in the module docstring):

    * a class already at/above ``target_groups`` gets ``0`` - no augmentation;
    * otherwise ``copies = ceil(needed / n)`` clamped to
      ``[min_copies, max_copies]``, where ``needed = target - n``.

    Parameters:
        counts: ``{MovementId: n_cleaned_groups}``.
        cfg: The module ``CONFIG`` (uses ``target_groups``/``min``/``max``).

    Returns:
        ``{MovementId: copies_per_group}`` (0 = skip that class).

    Example:
        plan_augmentation({1: 4, 2: 9}, CONFIG)   # {1: 2, 2: 0}
    """
    plan: dict[int, int] = {}
    for mid, n in counts.items():
        if n >= cfg["target_groups"]:
            plan[mid] = 0
            continue
        needed = cfg["target_groups"] - n
        copies = int(np.ceil(needed / max(n, 1)))
        plan[mid] = int(min(max(copies, cfg["min_copies"]), cfg["max_copies"]))
    return plan


def print_augmentation_plan(counts: dict[int, int], plan: dict[int, int]) -> None:
    """Print the per-class decision (and the reason) before running it."""
    print(f"\n{'MovementId':>12}{'清洗后组数':>12}{'每组合成':>10}{'增强后约':>10}")
    print("-" * 46)
    for mid in counts:
        c = plan[mid]
        after = counts[mid] * (1 + c)
        why = "已足够" if c == 0 else f"补到≈{after}"
        print(f"{mid:>12}{counts[mid]:>12}{c:>10}{why:>12}")
    print("-" * 46)


# ---------------------------------------------------------------------------
# Stage 5: augmentation through augment_imu internals
# ---------------------------------------------------------------------------
def run_augmentation(src: Path, dst: Path, *, plan: dict[int, int],
                     methods: list[str], seed: int,
                     group: int | None = None) -> tuple[int, int] | None:
    """Write ``src`` + augmented copies to ``dst`` (blank-line grouped).

    ``augment_imu.main()`` is CLI-only and *computes its own* counts, so its
    documented building blocks are reused directly instead:
    ``plan_methods`` (fair method mix per class) + ``write_outputs`` (the
    blank-line writer).  Input must be gravity-free (``clean_imu`` output).

    Parameters:
        src: Cleaned CSV (gravity already removed).
        dst: Output CSV that will hold originals + augmented groups.
        plan: ``{MovementId: copies_per_group}``; classes with 0 are skipped.
        methods: Allowed augmentation method keys.
        seed: RNG seed.
        group: Optional single ``MovementId`` kept when copying the originals.

    Returns:
        ``(n_augmented_groups, n_augmented_rows)``, or ``None`` when nothing
        could be augmented or the stage failed (the error is printed).

    Example:
        run_augmentation(cleaned, merged, plan={1: 3}, methods=M, seed=0)
    """
    import augment_imu
    from imu_common import load_groups, read_raw_groups

    counts = {mid: c for mid, c in plan.items() if c > 0}
    try:
        groups = load_groups(str(src))
        groups = [g for g in groups if g[1] in counts]
        if not groups:
            return 0, 0

        header = header_columns(src)
        available = [m for m in methods if m in augment_imu.METHODS]
        if "yaw" in available and not all(c in header
                                           for c in imu_common.ANGLE_COLS):
            available.remove("yaw")
            note("输入缺少 AngleX/Y/Z，yaw 增强自动跳过")
        if not available:
            fail("5/6 数据增强", ValueError("没有可用的增强方式"))
            return None

        rng = np.random.default_rng(seed)
        method_plan, by_mid = augment_imu.plan_methods(groups, counts,
                                                       available, rng)
    except (Exception, SystemExit) as exc:      # noqa: BLE001
        fail("5/6 数据增强", exc)
        return None

    print("\n实际生效的增强计划:")
    augment_imu.print_method_balance(method_plan, by_mid, available)

    # ``write_outputs`` / ``augment_group`` only read a handful of argparse
    # fields; a SimpleNamespace keeps this script independent of the CLI parser.
    # ``group`` must exist because the merge branch checks it.
    args = types.SimpleNamespace(
        group=group,
        jitter_min=0.03, jitter_max=0.10,
        scale_min=0.9, scale_max=1.1,
        yaw_max=180.0,
        stretch_slice_min=0.90, stretch_slice_max=1.00,
        stretch_target=2.0, stretch_fs=200.0,
        dropout_p=0.05, local_dropout_p=0.20,
        bias_max=2.0, bias_drift_max=0.3,
    )
    try:
        raw_groups = read_raw_groups(str(src))
        n_groups, n_rows = augment_imu.write_outputs(
            str(dst), groups, method_plan, rng, args,
            has_gravity=False, header=header, raw_groups=raw_groups,
            tag=True, merge=True)
    except (Exception, SystemExit) as exc:      # noqa: BLE001
        fail("5/6 数据增强", exc)
        return None
    return int(n_groups), int(n_rows)


# ---------------------------------------------------------------------------
# Stage 6: feature extraction
# ---------------------------------------------------------------------------
def run_features(csv_path: Path, out_dir: Path, *, stretch_ratio: float,
                 seed: int) -> bool:
    """Run ``sliding_window_features`` and write ``features_new_user/``.

    Reuses ``load_groups`` / ``assign_modes`` / ``estimate_recording_bias`` /
    ``run`` from the module, i.e. the exact same writer as the reference
    ``features/`` folder, so the 11 CSVs are byte-layout compatible.

    Parameters:
        csv_path: Cleaned (optionally augmented) CSV.
        out_dir: Destination folder for the feature CSVs.
        stretch_ratio: Fraction of groups stretched onto the 2 s grid.
        seed: Windowing RNG seed.

    Returns:
        True when the feature CSVs were written, False on failure (the error
        is printed, never raised).

    Example:
        run_features(merged, HERE / "features_new_user", stretch_ratio=1.0,
                     seed=0)
    """
    import copy
    import sliding_window_features as swf

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = copy.deepcopy(swf.CONFIG)
        cfg["seed"] = int(seed)
        cfg["stretch_ratio"] = float(stretch_ratio)

        groups = imu_common.load_groups(str(csv_path))
        if not groups:
            fail("6/6 特征提取", ValueError("没有可提取特征的数据组"))
            return False
        imu_common.print_group_summary(groups)

        modes = swf.assign_modes(groups, cfg["stretch_ratio"], cfg["seed"],
                                 cfg["win_sec"], cfg["fs"])
        bias_map, spread_map = swf.estimate_recording_bias(
            groups, cfg["gyro_bias"]["static_sec"], cfg["fs"])
        print(f"\n窗口: {cfg['win_sec']} s @ {cfg['fs']} Hz = "
              f"{int(round(cfg['win_sec'] * cfg['fs']))} 点, "
              f"拉伸比例 {cfg['stretch_ratio']:.0%}")
        for rid in sorted(bias_map):
            print(f"  录制 {rid}: "
                  + ", ".join(f"{v:+.2f}" for v in bias_map[rid])
                  + f"   (组间离散 {spread_map[rid]:.2f})")

        swf.run(groups, modes, bias_map, cfg, str(out_dir))
    except (Exception, SystemExit) as exc:      # noqa: BLE001
        fail("6/6 特征提取", exc)
        return False
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """Parse the few overrides of :data:`CONFIG`.

    Example:
        args = parse_args()
    """
    p = argparse.ArgumentParser(description="新用户小样本 → 清洗/增强/特征 一条龙")
    p.add_argument("--input", default=CONFIG["input"], help="输入 CSV")
    p.add_argument("--out-dir", default=CONFIG["out_dir"],
                   help="特征输出目录（默认 ./features_new_user）")
    p.add_argument("--work-dir", default=CONFIG["work_dir"],
                   help="中间产物目录（清洗结果/报告/增强文件）")
    p.add_argument("--target-groups", type=int, default=CONFIG["target_groups"])
    p.add_argument("--min-copies", type=int, default=CONFIG["min_copies"])
    p.add_argument("--max-copies", type=int, default=CONFIG["max_copies"])
    p.add_argument("--methods", default=",".join(CONFIG["methods"]),
                   help="允许的增强方式（逗号分隔）")
    p.add_argument("--stretch-ratio", type=float, default=CONFIG["stretch_ratio"])
    p.add_argument("--seed", type=int, default=CONFIG["seed"])
    p.add_argument("--target-fs", type=float, default=CONFIG["target_fs"],
                   help="特征网格采样率（默认 200 Hz，不要改）")
    p.add_argument("--no-resample", action="store_true",
                   help="跳过插帧（输入已经是 200 Hz 时用）")
    p.add_argument("--group", type=int, default=None,
                   help="只处理某个 MovementId（调试用）")
    p.add_argument("--drop-outliers", action="store_true",
                   help="让 clean_imu 直接剔除时长/角速度异常组（默认只告警）")
    p.add_argument("--no-augment", action="store_true",
                   help="跳过增强，直接用清洗后数据提特征")
    p.add_argument("--dry-run", action="store_true",
                   help="只打印计划，不写任何文件")
    return p.parse_args()


def main() -> int:
    """Run every stage in order and report where the outputs landed.

    Example:
        main()
    """
    args = parse_args()
    cfg = dict(CONFIG)
    cfg.update(target_groups=args.target_groups, min_copies=args.min_copies,
               max_copies=args.max_copies, seed=args.seed,
               stretch_ratio=args.stretch_ratio, target_fs=args.target_fs)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    src = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    work = Path(args.work_dir).resolve()
    if not src.is_file():
        print(f"输入文件不存在: {src}", file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)

    print(f"输入    : {src}")
    print(f"特征输出: {out_dir}")
    print(f"中间目录: {work}")

    # ---- 0. sanity -------------------------------------------------------
    banner("0/6 数据概览")
    raw_result = None
    try:
        header = header_columns(src)
        print(f"表头 ({len(header)} 列): {header}")
    except Exception as exc:                    # noqa: BLE001
        fail("0/6 数据概览", exc)
        return 2
    raw_counts = count_groups_by_id(src)
    print_group_table(raw_counts, "清洗前各组数")
    if not raw_counts:
        fail("0/6 数据概览", ValueError("输入文件里没有可用的动作组"))
        return 2
    for mid, n in raw_counts.items():
        if n < cfg["warn_below_groups"]:
            note(f"MovementId {mid} 只有 {n} 组，少于建议值 "
                 f"{cfg['warn_below_groups']}，结果会很吵")

    cleaned = work / "cleaned_new_user.csv"
    merged = work / "augmented_new_user.csv"
    resampled = work / "resampled_new_user.csv"
    report_stem = work / "cleaning"

    # ---- 1. resample to the 200 Hz feature grid ---------------------------
    banner(f"1/6 插帧到 {cfg['target_fs']:.0f} Hz")
    pipeline_src = src
    if args.no_resample:
        note("--no-resample：直接使用原始采样率")
    else:
        src_fs = detect_source_fs(src)
        if src_fs >= cfg["target_fs"] * 0.98:
            note(f"源采样率 {src_fs:.1f} Hz 已达标，跳过插帧")
        elif args.dry_run:
            note(f"[dry-run] 源采样率 {src_fs:.1f} Hz，将插帧到 "
                 f"{cfg['target_fs']:.0f} Hz → {resampled.name}")
        else:
            note(f"源采样率 {src_fs:.1f} Hz，插帧到 {cfg['target_fs']:.0f} Hz")
            if resample_to_fs(src, resampled, cfg["target_fs"]) is None:
                print("插帧失败，终止。", file=sys.stderr)
                return 2
            pipeline_src = resampled

    # ---- 2. wearing-error diagnosis (read-only) ---------------------------
    banner("2/6 佩戴诊断 diagnose_flip（只读，不改文件）")
    try:
        raw_result = run_diagnosis(src)
    except (Exception, SystemExit) as exc:      # noqa: BLE001
        # Diagnosis is advisory only; continue without it.
        fail("2/6 佩戴诊断", exc)
        raw_result = {}
    status = raw_result.get("status", "uncertain")
    note(f"结论: {status} / {raw_result.get('status_text', '')}")
    flagged = {k: v for k, v in raw_result.get("wear_flip_groups", {}).items()
               if v}
    if flagged:
        note(f"疑似戴反/做反的组: {flagged}")

    # ---- 3. cleaning ------------------------------------------------------
    banner("3/6 清洗 clean_imu")
    if args.dry_run:
        note(f"[dry-run] 将执行 clean_imu → {cleaned}")
        after_counts = raw_counts
    else:
        ok = run_cleaning(pipeline_src, cleaned, report_stem, group=args.group,
                          force_keep_outliers=not args.drop_outliers)
        if not ok:
            print("清洗未完成，终止。", file=sys.stderr)
            return 3
        after_counts = count_groups_by_id(cleaned)
        if not after_counts:
            print("清洗后没有可用的动作组，终止。", file=sys.stderr)
            return 3
        print_group_table(after_counts, "清洗后各组数")
        if args.group is None:
            lost = {m: raw_counts.get(m, 0) - after_counts.get(m, 0)
                    for m in raw_counts}
            lost = {m: d for m, d in lost.items() if d}
            if lost:
                note(f"相比原始文件减少的组数: {lost}")
        if not after_counts:
            print("清洗后没有剩余数据组，终止。", file=sys.stderr)
            return 3

    # ---- 4. augmentation decision ----------------------------------------
    banner("4/6 增强策略（按清洗后组数决定）")
    plan = plan_augmentation(after_counts, cfg)
    print_augmentation_plan(after_counts, plan)
    need_augment = (not args.no_augment) and any(c > 0 for c in plan.values())
    if args.no_augment:
        note("--no-augment：跳过增强")
    elif not need_augment:
        note(f"每类都不少于 {cfg['target_groups']} 组，无需增强")

    feature_src = cleaned
    # ---- 5. augmentation --------------------------------------------------
    if need_augment:
        banner("5/6 数据增强 augment_imu")
        if args.dry_run:
            note(f"[dry-run] 将写出 {merged}")
        else:
            result = run_augmentation(
                cleaned, merged, plan=plan, methods=methods, seed=cfg["seed"],
                group=args.group)
            if result is None:
                print("增强失败，改用清洗后数据直接提特征。", file=sys.stderr)
            else:
                n_groups, n_rows = result
                note(f"新增增强组 {n_groups} 个 / {n_rows} 行 → {merged.name}")
                merged_counts = count_groups_by_id(merged)
                print_group_table(merged_counts, "增强后各组数（含原组）")
                feature_src = merged
    else:
        banner("5/6 数据增强（跳过）")

    # ---- 6. features ------------------------------------------------------
    banner("6/6 特征提取 sliding_window_features")
    if args.dry_run:
        note(f"[dry-run] 将写出 {out_dir}")
        return 0
    if not run_features(feature_src, out_dir,
                        stretch_ratio=cfg["stretch_ratio"], seed=cfg["seed"]):
        print("特征提取未完成，终止。", file=sys.stderr)
        return 4

    written = sorted(p.name for p in out_dir.glob("*.csv"))
    banner("完成")
    note(f"特征目录: {out_dir}")
    note(f"文件: {', '.join(written)}")
    note("格式与 imu_pipeline/features 完全一致（首列 MovementId，记录间空行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
