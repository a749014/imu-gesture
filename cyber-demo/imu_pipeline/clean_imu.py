# clean_imu.py
"""Unified IMU cleaning pipeline.

Pipeline order (it matters, do not shuffle the steps):

    pre-clean  drop duration outliers + flag/ask violent gyro shake
    step 0  BLE packet-loss detection + linear interpolation   (optional)
            groups whose loss is too large are now DROPPED, not repaired
    step 0b accel-bias removal in the ORIGINAL (body) frame     (new)
            bias is pooled per collector (MovementId restarts at 1)
    step 0c gravity estimate + attitude normalisation           (new)
            rotate every group so that its opening attitude is identity
    step 1  median filter on Acc + Gyro                        (remove spikes)
    step 2  Butterworth low-pass OR wavelet soft threshold     (remove noise)
    step 3  mean (moving-average) filter on AccX/Y/Z + GyroY   (final smoothing)
    step 4  gravity removal using the normalised AngleX/Y/Z    (linear accel)

All parameters live in ``CONFIG`` at the top of this file; no other file needs
editing. Every step runs **per blank-line action group** (one group = one
complete gesture execution), so a filter transient can never leak from one
repetition into the next.

WHY THE ORDER IS FIXED
----------------------
1. BLE first: a missing packet must be restored before any mean/bias estimate
   is computed, otherwise the gap biases every statistic.
2. Accel bias second: it is a constant offset in the ORIGINAL body frame, so
   it must be removed while the axes still are the device axes. Rotating first
   would smear the bias over all three axes.
3. Gravity + normalisation third: only after the bias is gone can gravity be
   read from the static window, and only then can the group be rotated so its
   opening attitude becomes identity (removes "how the device was held").
4. Spikes next: a median filter must see the raw spike. If you low-pass
   first, the spike is smeared over the whole filter kernel and the median
   filter can no longer recognise it.
5. Low-pass after that: it removes the wideband noise that survives the median
   filter and would otherwise be amplified by differentiation-style features.
6. Mean pass last: low-pass filtering (especially wavelet soft thresholding)
   can leave single-sample steps at the segment edges, and the user-specified
   channels (AccX/Y/Z, GyroY) are exactly the ones used by the gesture
   classifier, so they get one final moving-average smoothing.
7. Gravity removal last: gravity must be removed from the *filtered*
   acceleration so that the residual noise of the raw signal is not folded into
   the linear acceleration.

IMPORTANT FOR INFERENCE (read ``print_inference_notes``)
--------------------------------------------------------
The CSV written by this script stores *linear* acceleration in a *normalised*
body frame: the per-collector accel bias has been removed, the group has been
rotated by R0, and gravity has been subtracted.

A model trained on this file only works if the live data at inference time
goes through the SAME steps (same bias constant, same R0 rule, same filters).
Feeding raw accelerometer values shifts every input channel by up to 1 g and
silently destroys accuracy.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pywt
from scipy.ndimage import median_filter as ndi_median_filter
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

from gyro_bias_removal import (acc_bias_from_window, aggregate_acc_bias,
                               estimate_noise_floor, find_static_window,
                               segment_subjects)
from imu_common import (ACC_COLS, ANGLE_COLS, GYRO_COLS, load_groups,
                        print_group_summary, setup_matplotlib_cjk)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ============================================================================
# CONFIG -- every tunable of every step lives here.
# ============================================================================
CONFIG = {
    # ------------------------------------------------------------------
    # Input / output files (absolute paths are filled in from OUT_DIR so the
    # script can be started from any directory).
    # ------------------------------------------------------------------
    "io": {
        "input_csv": os.path.join(OUT_DIR, "merged_imu.csv"),
        "output_csv": os.path.join(OUT_DIR, "cleaned_imu_merged.csv"),
        "report_json": os.path.join(OUT_DIR, "cleaning_report.json"),
        "figure_png": os.path.join(OUT_DIR, "cleaning_steps.png"),
        # Which blank-line group is drawn in the comparison figure.
        # Use the group index (1..1473) or None to skip the figure entirely.
        "figure_group_id": 1,
        "save_csv": True,
    },

    # ------------------------------------------------------------------
    # pre-clean (runs BEFORE step 0): reject broken action groups
    #
    # A group is one complete gesture execution, so a bad group cannot be
    # trimmed sample-wise without inventing motion: it is removed as a whole.
    # ------------------------------------------------------------------
    "pre_clean": {
        "enabled": True,
        # Duration outliers are detected per MovementId with a robust
        # median/MAD z-score (long AND short groups are both suspicious).
        "duration": {
            "enabled": True,
            # "MovementId" -> class-specific distribution, "global" -> one
            # distribution for every action.
            "group_by": "MovementId",
            # A class needs this many groups before its own median/MAD is
            # trusted; smaller classes fall back to the global distribution.
            "min_groups_for_stats": 8,
            # |duration - median| / (1.4826 * MAD) above this is an outlier.
            # 4.0 keeps ~1% of the dataset and still catches truncated/merged
            # captures (e.g. the 0.18 s and 4.86 s groups in data_1.csv).
            "mad_threshold": 4.0,
            # Optional hard guards. None disables them; they are applied in
            # addition to the robust z-score when set.
            "hard_min_seconds": None,
            "hard_max_seconds": None,
            # "ask"  -> list the flagged groups and let the user decide
            #           (all / none / a comma-separated list of group_id).
            # "drop" -> remove every flagged group without asking.
            # "keep" -> only warn, keep every group.
            "action": "ask",
        },
        # A gyro magnitude far above the same action's normal range means the
        # user shook the device instead of performing the gesture. These
        # groups are LISTED and the user decides whether to remove them.
        "gyro_shake": {
            "enabled": True,
            "percentile": 99.0,        # per-group robust amplitude statistic
            "mad_threshold": 4.0,      # one-sided robust z-score threshold
            "abs_limit_dps": 800.0,    # absolute p99 limit in deg/s
            "min_samples": 32,         # shorter groups only use abs_limit
            "action": "ask",           # "ask" / "drop" / "keep"
        },
    },

    # ------------------------------------------------------------------
    # step 0: BLE packet-loss detection and repair
    # ------------------------------------------------------------------
    "step0_ble": {
        "enabled": True,
        # Only "linear" is implemented: missing samples are linearly
        # interpolated between their two neighbours.
        "method": "linear",
        # Nominal device rate; used only for documentation and as a sanity
        # bound. The actual reference rate is measured from the dataset
        # (median of rows/second over all groups) because the WT901 clock runs
        # about 1.5% faster than ProgramRuntime.
        "fs_nominal": 200.0,
        # A group is treated as "lossy" only when the missing-sample ratio
        # exceeds this value. It must stay ABOVE the timestamp-quantisation
        # noise: ProgramRuntime is stamped per BLE packet and quantised to the
        # ~30 ms connection interval, so a 1-3 s group carries a fake deficit
        # of up to +-6..12 samples (~1.5%). 0.05 = 5% is safely above it, so
        # data_1.csv (true loss = 0) is not touched.
        "loss_threshold": 0.05,
        # At least this many missing samples before anything is interpolated
        # (12 samples ~= two BLE packets).
        "min_missing": 12,
        # Groups shorter than this cannot support loss detection at all: the
        # +-30 ms stamp error is a huge fraction of a 0.3 s gesture.
        "min_group_seconds": 0.5,
        # Groups that lost more than this ratio are reported but NOT repaired:
        # interpolating 20% of a gesture would fabricate half the motion.
        "max_fill_ratio": 0.15,
        # Reject the whole group instead of passing an unrepaired gesture on.
        "drop_too_lossy": True,
        # Total deficit ratio above which the group is dropped.
        "drop_loss_threshold": 0.15,
        # A single BLE burst covering more than this many nominal samples is
        # also treated as unrecoverable consecutive loss. Normal batch gaps
        # in data_1.csv hide at most 29 samples (150 ms), so 40 is safe.
        # An absolute count is used instead of a ratio: on a short 0.5 s group
        # a normal 60-90 ms batch gap already looks like 10-20% of the group.
        "max_consecutive_missing": 40,
        # "fill_only"     -> only insert the missing samples, keep the original
        #                    (non-uniform, BLE-batched) timestamps.
        # "index_uniform" -> additionally relabel the time axis as k / fs_ref
        #                    (sample values untouched, only time changes).
        "time_axis": "fill_only",
    },

    # ------------------------------------------------------------------
    # step 0b: accelerometer bias subtraction in the ORIGINAL (body) frame
    #
    # Runs after the BLE repair and BEFORE any rotation, because the bias is a
    # constant of the device axes. Estimating it needs gravity:
    #     b = mean(a_static) - R(angle_static)^T . [0, 0, 1]
    # The magnitude is pinned to 1 g (from one orientation, bias-along-gravity
    # and g itself are not separable).
    #
    # The static window is NOT assumed to be at the group start: it is searched
    # over the whole group, with adaptive thresholds, because some captures
    # start with the gesture already in progress and every collector holds
    # still for a different length of time.
    # ------------------------------------------------------------------
    "step0b_acc_bias": {
        "enabled": False,
        # Sliding window length; 0.2 s (~40 samples) is the shortest window
        # that gives a stable mean on this sensor.
        "static_window_s": 0.2,
        # Sliding step; 0.1 s = 50% overlap, enough to find any still stretch.
        "search_step_s": 0.1,
        "min_window_rows": 8,
        # Adaptive thresholds: a window is static when its |gyro| RMS is below
        # max(noise_sigma_mult * sigma_gyro,
        #     motion_ratio * p90(|gyro| of the whole group))
        # and its |a| std is below
        #     max(acc_std_sigma_mult * sigma_acc, acc_std_floor_g).
        # The noise floor is measured from first differences, so a slow
        # gesture cannot inflate it. Measured on merged_imu.csv:
        # sigma_gyro ~ 2.31 deg/s, sigma_acc ~ 0.014 g, 77% of the groups find
        # their own window with these values.
        "noise_sigma_mult": 4.0,
        "motion_ratio": 0.15,
        "acc_std_sigma_mult": 3.0,
        "acc_std_floor_g": 0.02,
        # A static window must also read ~1 g before the bias is removed.
        "gravity_dev_max_g": 0.15,
        "g_value": 1.0,
        # Per-collector pooling (a collector = MovementId restarts at 1).
        # Within a collector the bias is a constant, so the per-group values
        # are reduced with a median after discarding MAD outliers.
        "subject_min_groups": 5,
        "mad_threshold": 4.0,
        # Safety net: a collector whose bias is farther than this from the
        # pooled median is contaminated (e.g. every window was slow motion)
        # and falls back to the pooled value. Cross-collector spread on
        # merged_imu.csv is ~0.005-0.015 g, so 0.03 g is a clear outlier.
        "subject_outlier_g": 0.03,
        # Gravity magnitude measured on a static window after bias removal is
        # used by step 4; values outside this range fall back to 1.0.
        "gravity_clamp_g": [0.85, 1.15],
    },

    # ------------------------------------------------------------------
    # step 0c: attitude normalisation
    #
    # The reference attitude R0 is the mean attitude of the first few samples
    # of the group (the fused angles are continuous, so no static window is
    # needed -- this also works when the gesture starts immediately). The whole
    # group is rotated by R0, so every repetition starts from identity:
    #     a' = R0 a,  w' = R0 w,  R'(t) = R(t) R0^T -> new AngleX/Y/Z
    # R0 (not R0^T) is used because a_body = R0^T g_nav at rest, so R0 maps the
    # measured gravity back onto +Z and keeps step 4 (which assumes
    # g_nav = [0, 0, g]) physically consistent.
    # ------------------------------------------------------------------
    "step0c_attitude_norm": {
        "enabled": False,
        # 5 samples ~= 25 ms at 203 Hz: short enough that a moving start does
        # not accumulate rotation, long enough to average the angle noise.
        "ref_points": 5,
        # Rotate the angular velocity as well: it lives in the body frame too.
        "rotate_gyro": True,
        # Recompute AngleX/Y/Z from R(t) R0^T so step 4 and the model see a
        # normalised attitude instead of the raw fused angles.
        "rewrite_angles": True,
    },

    # ------------------------------------------------------------------
    # step 1: median filter (spike removal)
    # ------------------------------------------------------------------
    "step1_median": {
        "enabled":False,
        # Odd kernel length in samples. 3 removes single-sample spikes without
        # flattening a gesture peak; 5 is stronger but starts rounding peaks.
        # ms -> points: N = round(ms/1000 * fs), +1 if even. At fs_ref 202.8 Hz
        # 30 ms -> 6.08 -> 7 points (34.5 ms); 15 ms -> 3 points (14.8 ms).
        "window": 2,
        # "acc_gyro" -> AccX/Y/Z + GyroX/Y/Z (6 channels, default)
        # "all"      -> the 6 channels plus AngleX/Y/Z
        # A list of explicit column names is also accepted.
        "scope": "acc_gyro",
        # Smoothing the fused attitude angles makes the gravity estimate
        # steadier but lagging; keep False unless you explicitly want it.
        "filter_angle_channels": False,
    },

    # ------------------------------------------------------------------
    # step 2: low-pass / wavelet noise removal
    # ------------------------------------------------------------------
    "step2_lowpass": {
        "enabled": True,
        # "butter"  -> zero-phase Butterworth low-pass (offline, recommended)
        # "wavelet" -> Donoho universal soft threshold (offline only)
        "method": "wavelet",
        "scope": "acc_gyro",
        # Which sampling rate the filter is designed for:
        #   "reference" -> one dataset-wide fs_ref for every group (default).
        #                  Keeps the effective cut-off identical across all
        #                  repetitions; per-group duration estimates carry a
        #                  +-4% error from the 30 ms BLE stamp quantisation.
        #   "per_group" -> each group uses its own measured (n-1)/duration.
        "fs_source": "reference",
        # Extra angle smoothing, same switch as step 1.
        "filter_angle_channels": False,
        "butter": {
            # Gesture energy is essentially below 15 Hz; >15 Hz still holds
            # 39% of the Acc energy and 16% of the Gyro energy in data_1.csv.
            "cutoff_hz": 30.0,
            "order": 4,
            # True  -> filtfilt (zero phase, no delay; needs the whole group)
            # False -> causal sosfilt (usable in real-time inference)
            "zero_phase": True,
        },
        "wavelet": {
            "wavelet": "db4",        # "db4" / "sym6" both work well on IMU data
            "level": 4,              # auto-clipped to the maximum allowed level
            "mode": "soft",          # "soft" is smoother, "hard" keeps amplitude
            "threshold_scale": 1.0,  # multiply the universal threshold
        },
    },

    # ------------------------------------------------------------------
    # step 3: mean (moving-average) filter on the channels the classifier
    # uses most. A boxcar average is a mild low-pass: it shaves the residual
    # single-sample steps left by step 2 without the peak-flattening of a
    # median kernel.
    # ------------------------------------------------------------------
    "step3_mean": {
        "enabled": False,
        # "mean"   -> centred boxcar moving average (default)
        # "median" -> same position, but a median kernel instead
        "method": "mean",
        # Kernel length in samples. 3 -> 14.8 ms at 203 Hz (mild).
        # 5 -> 24.7 ms, 7 -> 34.5 ms (a "30 ms" window). A 50 ms average
        # (10 samples) is what check_mean_filter.py analyses; that is much more
        # aggressive. Formula: N = round(ms/1000 * fs), +1 if even.
        "window": 2,
        "channels": ["AccX(g)", "AccY(g)", "AccZ(g)", "GyroY(deg/s)"],
    },

    # ------------------------------------------------------------------
    # step 4: gravity removal
    # ------------------------------------------------------------------
    "step4_gravity": {
        "enabled": True,
        # "angles"  -> g_body = R(roll, pitch, yaw)^T @ [0, 0, g]  (recommended)
        # "lowpass" -> estimate gravity as a heavily low-passed acceleration
        "method": "angles",
        "acc_columns": list(ACC_COLS),
        "angle_columns": list(ANGLE_COLS),
        "g_value": 1.0,          # 1.0 because accelerations are in g units
        # Only used when method == "lowpass".
        "gravity_cutoff_hz": 0.5,
        # Keep the pre-removal acceleration as AccX_raw(g) / AccY_raw(g) /
        # AccZ_raw(g) columns in the output (useful for debugging, off by
        # default so the header stays identical to the input file).
        "keep_raw_acc": False,
    },
}


# ============================================================================
# Small helpers
# ============================================================================
def resolve_channels(spec):
    """Turn a channel specification into a concrete list of column names.

    Parameters:
        spec: Either a scope keyword ("acc_gyro", "acc", "gyro", "all") or an
            explicit sequence of column names.

    Returns:
        List of column names taken from ``imu_common``.

    Example:
        resolve_channels("acc_gyro")
        # ['AccX(g)', 'AccY(g)', 'AccZ(g)', 'GyroX(deg/s)', ...]
    """
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("acc_gyro", "accgyro", "6"):
            return list(ACC_COLS) + list(GYRO_COLS)
        if key in ("all", "all9", "9"):
            return list(ACC_COLS) + list(GYRO_COLS) + list(ANGLE_COLS)
        if key == "acc":
            return list(ACC_COLS)
        if key == "gyro":
            return list(GYRO_COLS)
        raise ValueError(f"未知的通道范围: {spec!r}")
    return list(spec)


def add_angle_channels(scope_spec, flag):
    """Append the three attitude-angle columns when ``flag`` is True.

    Parameters:
        scope_spec: Scope keyword or explicit list (see ``resolve_channels``).
        flag: True to extend the resolved channel list with AngleX/Y/Z.

    Returns:
        List of column names, possibly including the angle columns.

    Example:
        add_angle_channels("acc_gyro", True)   # 9 columns
    """
    channels = resolve_channels(scope_spec)
    if flag:
        channels += [c for c in ANGLE_COLS if c not in channels]
    return channels


def group_sample_rate(sub, fallback):
    """Estimate the per-group sample rate from its (group-local) time axis.

    Parameters:
        sub: One group DataFrame containing ``t_sec``.
        fallback: Reference rate used when the time axis is degenerate.

    Returns:
        Sampling rate in Hz, clipped to [0.5, 2] x ``fallback`` so that a
        broken timestamp can never produce a nonsensical filter design.

    Example:
        fs = group_sample_rate(groups[0][3], 200.0)   # ~202.8
    """
    t = sub['t_sec'].to_numpy(float)
    if len(t) < 2:
        return float(fallback)
    duration = float(t[-1] - t[0])
    if duration <= 0:
        return float(fallback)
    rate = (len(t) - 1) / duration
    return float(np.clip(rate, 0.5 * fallback, 2.0 * fallback))


def estimate_reference_rate(groups):
    """Measure the dataset-wide sample rate used as the loss budget.

    The WT901 pushes 8 samples per BLE packet and the packet timestamps are
    quantised to the connection interval, so ``1 / median(dt)`` is meaningless.
    The robust definition is "rows delivered per second of wall clock": the
    median over all groups of ``(n - 1) / duration``. Packet loss only lowers a
    few groups, so the median stays clean.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.

    Returns:
        Reference rate in Hz (about 203 Hz for ``data_1.csv``).

    Example:
        fs_ref = estimate_reference_rate(load_groups())
    """
    rates = []
    for _, _, _, sub in groups:
        t = sub['t_sec'].to_numpy(float)
        if len(t) > 1 and t[-1] > t[0]:
            rates.append((len(t) - 1) / (t[-1] - t[0]))
    if not rates:
        return 200.0
    return float(np.median(rates))


def allocate_integer(total, weights):
    """Split ``total`` identical items over bins proportionally to ``weights``.

    Uses the largest-remainder method so the parts always sum to ``total``
    exactly (plain rounding can lose or invent items).

    Parameters:
        total: Number of items to distribute (int >= 0).
        weights: Non-negative importance of every bin.

    Returns:
        Integer array of the same length as ``weights`` summing to ``total``.

    Example:
        allocate_integer(5, [1, 1, 3])   # -> array([1, 1, 3])
    """
    weights = np.asarray(weights, float)
    if total <= 0:
        return np.zeros(len(weights), dtype=int)
    if weights.sum() <= 0:
        weights = np.ones_like(weights)
    share = weights / weights.sum() * total
    alloc = np.floor(share).astype(int)
    remainder = int(total - alloc.sum())
    if remainder > 0:
        order = np.argsort(-(share - alloc), kind="stable")
        alloc[order[:remainder]] += 1
    return alloc


# ============================================================================
# Pre-clean: reject broken groups before step 0 touches them
# ============================================================================
def group_duration_seconds(sub):
    """Return the wall-clock span of one action group.

    Parameters:
        sub: One group DataFrame with a group-local ``t_sec`` column.

    Returns:
        Duration in seconds (0.0 for a degenerate group).

    Example:
        d = group_duration_seconds(groups[0][3])
    """
    t = sub['t_sec'].to_numpy(float)
    if len(t) < 2:
        return 0.0
    return float(t[-1] - t[0])


def robust_median_scale(values):
    """Compute a median and a robust MAD-based scale.

    The scale is ``1.4826 * MAD`` (consistent with a Gaussian sigma).  When
    more than half of the groups share exactly the same duration the MAD is
    zero, so the IQR and finally the std are used as fallbacks.

    Parameters:
        values: 1-D array of numbers.

    Returns:
        ``(median, scale)`` as floats; ``scale`` is never negative.

    Example:
        med, scale = robust_median_scale([1.0, 1.1, 1.2, 9.0])
    """
    x = np.asarray(values, float)
    median = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - median)))
    if scale <= 0.0:
        q1, q3 = np.percentile(x, [25, 75])
        scale = float((q3 - q1) / 1.349)
    if scale <= 0.0:
        scale = float(np.std(x))
    return median, scale


def detect_duration_outliers(groups, cfg):
    """Find groups whose duration is far from the class's concentrated mass.

    Detection is done per MovementId with ``|d - median| / (1.4826 * MAD)``,
    so both truncated captures (too short) and merged captures (too long) are
    rejected instead of being silently repaired by step 0.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        cfg: The ``CONFIG["pre_clean"]["duration"]`` sub-dictionary.

    Returns:
        ``(per_group, per_class)`` DataFrames; ``per_group`` has one row per
        source group with ``dur_z`` and ``duration_outlier`` columns.

    Example:
        detail, stats = detect_duration_outliers(groups, CONFIG["pre_clean"]["duration"])
    """
    rows = []
    for group_id, mid, recording_id, sub in groups:
        rows.append({
            "group_id": int(group_id),
            "MovementId": int(mid),
            "recording_id": int(recording_id),
            "n_samples": int(len(sub)),
            "duration_s": group_duration_seconds(sub),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame()

    threshold = float(cfg.get("mad_threshold", 4.0))
    min_groups = int(cfg.get("min_groups_for_stats", 8))
    per_class = str(cfg.get("group_by", "MovementId")) != "global"

    # Global fallback, also used for classes with too few groups.
    global_median, global_scale = robust_median_scale(frame["duration_s"])
    frame["dur_median"] = global_median
    frame["dur_scale"] = global_scale
    frame["dur_z"] = 0.0
    frame["duration_outlier"] = False
    frame["reason"] = ""

    stats_rows = []
    for mid, index in frame.groupby("MovementId").groups.items():
        idx = np.asarray(list(index), dtype=int)
        if per_class and len(idx) >= min_groups:
            median, scale = robust_median_scale(frame.loc[idx, "duration_s"])
            centre_source = "class"
        else:
            median, scale = global_median, global_scale
            centre_source = "global"

        values = frame.loc[idx, "duration_s"].to_numpy(float)
        z = np.abs(values - median) / (scale + 1e-12)
        mask = z > threshold
        hard_min = cfg.get("hard_min_seconds")
        hard_max = cfg.get("hard_max_seconds")
        if hard_min is not None:
            mask |= values < float(hard_min)
        if hard_max is not None:
            mask |= values > float(hard_max)

        frame.loc[idx, "dur_median"] = median
        frame.loc[idx, "dur_scale"] = scale
        frame.loc[idx, "dur_z"] = z
        frame.loc[idx, "duration_outlier"] = mask
        frame.loc[idx[mask], "reason"] = "duration_outlier"

        stats_rows.append({
            "MovementId": int(mid),
            "n_groups": int(len(idx)),
            "median_s": median,
            "mad_scale_s": scale,
            "min_s": float(np.min(values)),
            "max_s": float(np.max(values)),
            "n_flagged": int(mask.sum()),
            "centre_source": centre_source,
        })

    frame = frame.sort_values("dur_z", ascending=False).reset_index(drop=True)
    return frame, pd.DataFrame(stats_rows)


def detect_gyro_shake(groups, cfg):
    """Flag groups whose angular velocity is far above the normal range.

    Two complementary tests are used: a one-sided robust z-score of the
    per-group ``|gyro|`` percentile against the same MovementId, and an
    absolute p99 limit.  p99 (not max) is used so one isolated spike does not
    condemn an otherwise normal gesture.

    Parameters:
        groups: Output of :func:`imu_common.load_groups` (duration outliers
            should already be removed).
        cfg: The ``CONFIG["pre_clean"]["gyro_shake"]`` sub-dictionary.

    Returns:
        ``(per_group, per_class)`` DataFrames with ``gyro_outlier`` flags and
        the measured amplitude statistics.

    Example:
        detail, stats = detect_gyro_shake(groups, CONFIG["pre_clean"]["gyro_shake"])
    """
    percentile = float(cfg.get("percentile", 99.0))
    limit = cfg.get("abs_limit_dps")
    limit = float(limit) if limit is not None else np.inf

    rows = []
    for group_id, mid, recording_id, sub in groups:
        gyro = sub[GYRO_COLS].to_numpy(float)
        if len(gyro) == 0:
            continue
        magnitude = np.linalg.norm(gyro, axis=1)
        peak = int(np.argmax(magnitude))
        t = (sub['t_sec'].to_numpy(float) if 't_sec' in sub.columns
             else np.arange(len(sub), dtype=float))
        rows.append({
            "group_id": int(group_id),
            "MovementId": int(mid),
            "recording_id": int(recording_id),
            "n_samples": int(len(sub)),
            "gyro_p99": float(np.percentile(magnitude, percentile)),
            "gyro_max": float(magnitude[peak]),
            "gyro_mean": float(magnitude.mean()),
            "gyro_frac_above_limit": float(np.mean(magnitude > limit))
            if np.isfinite(limit) else 0.0,
            "peak_t_s": float(t[peak]),
        })
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame()

    threshold = float(cfg.get("mad_threshold", 4.0))
    min_samples = int(cfg.get("min_samples", 32))
    global_median, global_scale = robust_median_scale(frame["gyro_p99"])
    frame["gyro_median"] = global_median
    frame["gyro_scale"] = global_scale
    frame["gyro_z"] = 0.0
    frame["gyro_outlier"] = False
    frame["reason"] = ""

    stats_rows = []
    for mid, index in frame.groupby("MovementId").groups.items():
        idx = np.asarray(list(index), dtype=int)
        median, scale = robust_median_scale(frame.loc[idx, "gyro_p99"])
        values = frame.loc[idx, "gyro_p99"].to_numpy(float)
        counts = frame.loc[idx, "n_samples"].to_numpy(int)
        # One-sided: a low gyro value is not a violent shake.
        z = (values - median) / (scale + 1e-12)
        mask = ((z > threshold) & (counts >= min_samples)) | (values > limit)

        frame.loc[idx, "gyro_median"] = median
        frame.loc[idx, "gyro_scale"] = scale
        frame.loc[idx, "gyro_z"] = z
        frame.loc[idx, "gyro_outlier"] = mask
        frame.loc[idx[mask], "reason"] = "gyro_shake"

        stats_rows.append({
            "MovementId": int(mid),
            "n_groups": int(len(idx)),
            "median_p99_dps": median,
            "mad_scale_dps": scale,
            "max_p99_dps": float(np.max(values)),
            "n_flagged": int(mask.sum()),
        })

    frame = frame.sort_values("gyro_p99", ascending=False).reset_index(drop=True)
    return frame, pd.DataFrame(stats_rows)


def print_duration_report(frame, stats, cfg):
    """Print the per-class duration table and every detected outlier.

    Parameters:
        frame: Output of :func:`detect_duration_outliers` (per group).
        stats: Per-class statistics DataFrame from the same function.
        cfg: The duration sub-dictionary (for the threshold display).

    Returns:
        None. Results are printed.

    Example:
        print_duration_report(*detect_duration_outliers(groups, cfg), cfg)
    """
    hard_min = cfg.get("hard_min_seconds")
    hard_max = cfg.get("hard_max_seconds")
    print(f"时长分布（组内时间跨度；MAD z 阈值 = {cfg.get('mad_threshold', 4.0)}，"
          f"绝对下限 = {hard_min if hard_min is not None else '关闭'} s，"
          f"绝对上限 = {hard_max if hard_max is not None else '关闭'} s，"
          f"处置 = {cfg.get('action', 'ask')}）")
    if not stats.empty:
        print(f"{'Mid':>4}{'组数':>6}{'中位(s)':>10}{'MAD(s)':>9}"
              f"{'最小(s)':>9}{'最大(s)':>9}{'异常':>6}{'中心':>8}")
        for row in stats.itertuples(index=False):
            print(f"{row.MovementId:>4}{row.n_groups:>6}{row.median_s:>10.3f}"
                  f"{row.mad_scale_s:>9.3f}{row.min_s:>9.3f}"
                  f"{row.max_s:>9.3f}{row.n_flagged:>6}{row.centre_source:>8}")

    flagged = frame[frame["duration_outlier"]]
    if flagged.empty:
        print("结论：没有明显偏离集中分布的组时长。")
        return
    print(f"\n时长异常组（共 {len(flagged)} 个）:")
    print(f"{'group':>7}{'Mid':>4}{'rec':>5}{'rows':>7}{'dur(s)':>9}"
          f"{'z':>8}  方向")
    for row in flagged.itertuples(index=False):
        direction = "过长" if row.duration_s > row.dur_median else "过短"
        print(f"{row.group_id:>7}{row.MovementId:>4}{row.recording_id:>5}"
              f"{row.n_samples:>7}{row.duration_s:>9.3f}{row.dur_z:>8.2f}"
              f"  {direction}")


def print_gyro_report(frame, stats, cfg):
    """Print the per-class gyro table and every suspected shake group.

    Parameters:
        frame: Output of :func:`detect_gyro_shake` (per group).
        stats: Per-class statistics DataFrame from the same function.
        cfg: The gyro sub-dictionary (thresholds and absolute limit).

    Returns:
        None. Results are printed.

    Example:
        print_gyro_report(*detect_gyro_shake(groups, cfg), cfg)
    """
    percentile = cfg.get("percentile", 99.0)
    limit = cfg.get("abs_limit_dps")
    limit_text = f"{float(limit):.0f} deg/s" if limit is not None else "关闭"
    print(f"\n角速度幅度检查（每组 |ω| 的 p{percentile:.0f}；"
          f"同类 MAD z > {cfg.get('mad_threshold', 4.0)} 或 p{percentile:.0f} > "
          f"{limit_text}）")
    if not stats.empty:
        print(f"{'Mid':>4}{'组数':>6}{'中位p99':>10}{'MAD':>9}"
              f"{'最大p99':>10}{'异常':>6}")
        for row in stats.itertuples(index=False):
            print(f"{row.MovementId:>4}{row.n_groups:>6}"
                  f"{row.median_p99_dps:>10.1f}{row.mad_scale_dps:>9.1f}"
                  f"{row.max_p99_dps:>10.1f}{row.n_flagged:>6}")

    flagged = frame[frame["gyro_outlier"]]
    if flagged.empty:
        print("结论：没有发现远超同类正常范围的角速度组。")
        return
    print(f"\n角速度异常组（共 {len(flagged)} 个，全部列出）:")
    print(f"{'group':>7}{'Mid':>4}{'rec':>5}{'rows':>7}{'p99':>9}"
          f"{'max':>9}{'z':>7}{'peak_t':>8}  判定")
    for row in flagged.itertuples(index=False):
        reasons = []
        if row.gyro_z > float(cfg.get("mad_threshold", 4.0)):
            reasons.append("相对同类偏高")
        if limit is not None and row.gyro_p99 > float(limit):
            reasons.append("超过绝对上限")
        print(f"{row.group_id:>7}{row.MovementId:>4}{row.recording_id:>5}"
              f"{row.n_samples:>7}{row.gyro_p99:>9.1f}{row.gyro_max:>9.1f}"
              f"{row.gyro_z:>7.2f}{row.peak_t_s:>8.2f}  {'/'.join(reasons)}")


def ask_drop_outliers(frame, action, label, hint=""):
    """Ask the user whether the flagged groups should be removed.

    The flagged rows are printed again as a compact ``group_id`` list, so the
    user can answer with a comma-separated subset of those ids instead of
    having to scroll back to the full table.

    Parameters:
        frame: Flagged per-group rows (must contain ``group_id``; optional
            ``MovementId`` / ``n_samples`` / ``duration_s`` / ``dur_median`` /
            ``gyro_p99`` columns are shown to help the user decide).
        action: ``"ask"``, ``"drop"`` or ``"keep"``.
        label: Human-readable name used in the prompt (e.g. "角速度异常").
        hint: CLI flag printed when the session is non-interactive and the
            groups are therefore kept (e.g. ``"--duration-action drop"``).

    Returns:
        Set of group ids to drop (empty when the user keeps them).

    Example:
        drop_ids = ask_drop_outliers(flagged, "ask", "角速度异常",
                                     "--drop-gyro-outliers drop")
    """
    if frame is None or frame.empty:
        return set()
    ids = {int(v) for v in frame["group_id"]}
    if not ids:
        return set()
    if action == "drop":
        print(f"[{label}] 按配置自动剔除 {len(ids)} 组。")
        return ids
    if action == "keep":
        print(f"[{label}] 按配置保留 {len(ids)} 组。")
        return set()
    if not sys.stdin.isatty():
        print(f"[{label}] 当前不是交互终端，默认保留；"
              f"如需自动剔除请加 {hint or '--drop-gyro-outliers drop'}。")
        return set()

    print(f"\n候选 group_id（共 {len(ids)} 个）:")
    for row in frame.itertuples(index=False):
        details = []
        for col, template in (("MovementId", "Mid={:.0f}"),
                              ("n_samples", "rows={:.0f}"),
                              ("duration_s", "dur={:.3f}s"),
                              ("dur_median", "同类中位={:.3f}s"),
                              ("gyro_p99", "p99={:.1f}deg/s")):
            value = getattr(row, col, None)
            if value is None or value == "":
                continue
            try:
                details.append(template.format(float(value)))
            except (TypeError, ValueError):
                continue
        suffix = ("  " + "  ".join(details)) if details else ""
        print(f"  {int(row.group_id):>7}{suffix}")

    print(f"\n是否剔除以上 {len(ids)} 个{label}组？")
    print("  y = 全部剔除,  n/回车 = 全部保留,  "
          "或输入要剔除的 group_id（逗号分隔）")
    answer = input("选择: ").strip().lower()
    if answer in ("y", "yes", "是", "全部", "all"):
        return ids
    if answer in ("", "n", "no", "否", "不"):
        return set()

    chosen = set()
    for part in answer.replace("，", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            group_id = int(part)
        except ValueError:
            print(f"  忽略无法解析的输入: {part}")
            continue
        if group_id in ids:
            chosen.add(group_id)
        else:
            print(f"  忽略不在异常列表中的 group_id: {group_id}")
    return chosen


def lossy_drop_reason(info, cfg):
    """Decide whether a group is too lossy to keep.

    Parameters:
        info: ``repair_ble_group`` info dict for one group.
        cfg: The ``CONFIG["step0_ble"]`` sub-dictionary.

    Returns:
        ``"total_loss"``, ``"burst_loss"`` or ``None`` when the group is kept.

    Example:
        reason = lossy_drop_reason(info, CONFIG["step0_ble"])
    """
    if not cfg.get("drop_too_lossy", True):
        return None
    if info.get("status") == "disabled":
        return None
    if info.get("drop_reason"):          # already decided before interpolation
        return str(info["drop_reason"])
    threshold = float(cfg.get("drop_loss_threshold",
                               cfg.get("max_fill_ratio", 0.15)))
    if info.get("missing", 0) > 0 and info.get("loss_ratio", 0.0) >= threshold:
        return "total_loss"
    if int(info.get("max_consecutive_missing", 0)) > \
            int(cfg.get("max_consecutive_missing", 40)):
        return "burst_loss"
    return None


# ============================================================================
# Step 0: BLE packet-loss detection and linear interpolation
# ============================================================================
def repair_ble_group(sub, fs_ref, cfg):
    """Detect and linearly interpolate BLE-dropped samples of one group.

    Detection cannot use ``dt > 1.5 * period``: the WT901 writes one timestamp
    per BLE packet, so 8 samples share a stamp and the *normal* inter-packet
    interval is 30-60 ms (6-12 nominal periods). A naive threshold would
    "find" a 331-sample loss in every group of ``data_1.csv`` while the true
    loss is zero.

    The reliable budget is the row count: ``missing = duration * fs_ref + 1 - n``.
    If that budget is positive, the missing samples are spread over the largest
    inter-packet gaps (proportionally to how many periods each gap covers),
    which is where a dropped packet physically sits.

    Parameters:
        sub: One group DataFrame (must contain ``t_sec``).
        fs_ref: Dataset-wide reference rate in Hz.
        cfg: The ``CONFIG["step0_ble"]`` sub-dictionary.

    Returns:
        ``(repaired_frame, info)`` where ``info`` holds ``status``
        ("ok"/"no_loss"/"too_lossy"/"too_short"/"filled"/"disabled"),
        ``missing``, ``filled`` and ``loss_ratio``.

    Note:
        When ``cfg["time_axis"] == "index_uniform"`` the frame is rebuilt even
        when nothing is missing: sample *values* are untouched, only ``t_sec``
        and ``ProgramRuntime(s)`` are relabelled as ``k / fs_ref`` so the
        downstream filters and windows see an exactly uniform grid.

    Example:
        frame, info = repair_ble_group(groups[0][3], 203.0, CONFIG["step0_ble"])
        print(info["status"], info["filled"])
    """
    info = {"status": "ok", "missing": 0, "filled": 0, "loss_ratio": 0.0,
            "max_consecutive_missing": 0, "max_consecutive_ratio": 0.0}
    if not cfg.get("enabled", True):
        info["status"] = "disabled"
        return sub, info

    n = len(sub)
    if n < 2:
        return sub, info

    t = sub['t_sec'].to_numpy(float)
    duration = float(t[-1] - t[0])
    if duration <= 0:
        return sub, info

    uniform = str(cfg.get("time_axis", "fill_only")) == "index_uniform"
    period = 1.0 / fs_ref

    # ------------------------------------------------------------------
    # 1) How many samples are missing? (row-count budget, not dt threshold)
    # ------------------------------------------------------------------
    missing = 0
    if duration < float(cfg.get("min_group_seconds", 0.5)):
        # Too short for a trustworthy budget: +-30 ms stamp quantisation would
        # look like a 3-30% loss.
        info["status"] = "too_short"
    else:
        expected = duration * fs_ref + 1.0
        deficit = int(round(expected - n))
        loss_ratio = max(deficit, 0) / expected if expected > 0 else 0.0
        info["missing"] = max(deficit, 0)
        info["loss_ratio"] = loss_ratio

        # Largest single burst: a normal BLE batch gap hides a handful of
        # samples, while a real consecutive loss hides tens of them.
        dt = np.diff(t)
        max_gap = 0
        if dt.size:
            max_gap = int(max(0.0, np.max(np.round(dt / period) - 1.0)))
        info["max_consecutive_missing"] = max_gap
        info["max_consecutive_ratio"] = (max_gap / expected
                                         if expected > 0 else 0.0)

        # Reject BEFORE interpolating: filling a gesture that lost 20% of its
        # samples would fabricate motion.
        drop_reason = lossy_drop_reason(info, cfg)
        if drop_reason is not None:
            info["status"] = "too_lossy"
            info["drop_reason"] = drop_reason
            return sub, info

        if deficit < int(cfg.get("min_missing", 12)) or \
                loss_ratio < float(cfg.get("loss_threshold", 0.05)):
            info["status"] = "no_loss"
        elif loss_ratio > float(cfg.get("max_fill_ratio", 0.15)):
            # Too much is missing: interpolating would fabricate the gesture.
            info["status"] = "too_lossy"
        else:
            info["status"] = "filled"
            missing = deficit

    # Nothing to interpolate and nothing to relabel -> return untouched.
    if missing <= 0 and not uniform:
        return sub, info

    # ------------------------------------------------------------------
    # 2) Build the repaired / relabelled frame
    # ------------------------------------------------------------------
    if missing > 0:
        # Where did the samples go? A gap covering k nominal periods can hide
        # k-1 samples; distribute the budget accordingly.
        dt = np.diff(t)
        weights = np.clip(np.round(dt / period) - 1.0, 0.0, None)
        if weights.sum() <= 0:
            weights = dt.copy()
        alloc = allocate_integer(missing, weights)
    else:
        alloc = np.zeros(max(n - 1, 0), dtype=int)

    # Position of every original sample inside the repaired array.
    positions = np.concatenate([[0.0], np.cumsum(1.0 + alloc)])
    new_n = int(round(positions[-1])) + 1
    new_index = np.arange(new_n, dtype=float)

    meta_cols = {'group_id', 'MovementId', 'recording_id'}
    text_cols = {'Timestamp', 'DeviceName', 'MacAddress'}

    repaired = {}
    for col in sub.columns:
        values = sub[col].to_numpy()
        if col in meta_cols:
            # Constant inside a group: repeat instead of interpolating.
            repaired[col] = np.full(new_n, values[0])
        elif col == 't_sec':
            repaired[col] = (new_index / fs_ref if uniform
                             else np.interp(new_index, positions, t))
        elif col == 'ProgramRuntime(s)':
            first = float(pd.to_numeric(sub[col], errors='coerce').iloc[0])
            if uniform:
                repaired[col] = first + new_index / fs_ref
            else:
                repaired[col] = np.interp(
                    new_index, positions,
                    pd.to_numeric(sub[col], errors='coerce').to_numpy(float))
        elif col in text_cols or values.dtype.kind in "OUS":
            src = pd.Series(values)
            idx = np.clip(np.searchsorted(positions, new_index, 'right') - 1,
                          0, n - 1)
            repaired[col] = src.to_numpy()[idx]
        else:
            repaired[col] = np.interp(
                new_index, positions, pd.to_numeric(values, errors='coerce')
                .astype(float))

    info["filled"] = int(new_n - n)
    return pd.DataFrame(repaired), info


# ============================================================================
# Signal-processing primitives
# ============================================================================
def median_filter_signal(x, window):
    """Apply a nearest-edge median filter to a 1-D signal.

    ``scipy.ndimage.median_filter`` with ``mode='nearest'`` is used instead of
    ``scipy.signal.medfilt``: ``medfilt`` pads with zeros, which on a short
    group (32 rows) creates fake spikes at both edges.

    Parameters:
        x: 1-D signal.
        window: Kernel length in samples; even values are bumped up by one and
            values <= 1 or longer than the signal disable the filter.

    Returns:
        Filtered signal with the same length as ``x``.

    Example:
        y = median_filter_signal(df['GyroY(deg/s)'].to_numpy(float), 3)
    """
    window = int(window)
    if window % 2 == 0:
        window += 1
    x = np.asarray(x, dtype=float)
    if window <= 1 or len(x) < window:
        return x.copy()
    return ndi_median_filter(x, size=window, mode='nearest')


def mean_filter_signal(x, window):
    """Apply a centred moving-average (boxcar) filter to a 1-D signal.

    ``scipy.ndimage.uniform_filter1d`` with ``mode='nearest'`` repeats the edge
    sample instead of zero-padding it, so a short 32-row group does not get an
    artificial dip at both ends (a plain convolution with ``mode='same'`` would).

    A length-N boxcar has its -3 dB point near ``0.443 * fs / N``: 3 samples at
    203 Hz is a mild ~30 Hz smoothing, 10 samples a strong ~9 Hz one.

    Parameters:
        x: 1-D signal.
        window: Kernel length in samples; even values are bumped up by one and
            values <= 1 or longer than the signal disable the filter.

    Returns:
        Smoothed signal with the same length as ``x``.

    Example:
        y = mean_filter_signal(df['AccX(g)'].to_numpy(float), 3)
    """
    window = int(window)
    if window % 2 == 0:
        window += 1
    x = np.asarray(x, dtype=float)
    if window <= 1 or len(x) < window:
        return x.copy()
    return uniform_filter1d(x, size=window, mode='nearest')


def butter_lowpass(x, fs, cutoff_hz, order=4, zero_phase=True):
    """Low-pass a 1-D signal with a Butterworth filter.

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cutoff_hz: Cut-off frequency (-3 dB) in Hz; clamped to 0.45 * fs.
        order: Filter order (4 is a good compromise for gesture data).
        zero_phase: True applies forward+backward filtering (no group delay,
            offline only); False applies the causal filter (real-time ready).

    Returns:
        Filtered signal with the same length as ``x``.

    Example:
        y = butter_lowpass(x, 200.0, 15.0, order=4, zero_phase=True)
    """
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * float(fs)
    cutoff = float(min(cutoff_hz, 0.45 * fs))
    if cutoff <= 0 or nyq <= 0:
        return x.copy()
    sos = butter(int(order), cutoff / nyq, btype='low', output='sos')
    if zero_phase:
        try:
            return sosfiltfilt(sos, x)
        except ValueError:
            # Signal shorter than the padding requirement: fall back to the
            # causal filter instead of returning unfiltered data.
            return sosfilt(sos, x)
    return sosfilt(sos, x)


def wavelet_denoise(x, wavelet="db4", level=4, mode="soft",
                    threshold_scale=1.0):
    """Denoise a 1-D signal with Donoho's universal soft threshold.

    Parameters:
        x: 1-D signal.
        wavelet: PyWavelets mother wavelet name ("db4" / "sym6").
        level: Decomposition level; clipped to ``dwt_max_level``.
        mode: Thresholding mode, "soft" or "hard".
        threshold_scale: Multiplier on the universal threshold
            ``sigma * sqrt(2 ln n)``; smaller keeps more detail.

    Returns:
        Denoised signal truncated to ``len(x)``.

    Example:
        y = wavelet_denoise(x, "db4", 4, "soft")
    """
    x = np.array(x, dtype=np.float64, copy=True).ravel()
    if len(x) < 16:
        return x
    wavelet_obj = pywt.Wavelet(wavelet)
    max_level = pywt.dwt_max_level(len(x), wavelet_obj.dec_len)
    level = int(max(1, min(int(level), max_level)))
    coeffs = pywt.wavedec(x, wavelet_obj, level=level)

    # Robust noise sigma from the finest detail band.
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = float(threshold_scale) * sigma * np.sqrt(2.0 * np.log(len(x)))
    coeffs[1:] = [pywt.threshold(c, value=threshold, mode=mode)
                  for c in coeffs[1:]]
    out = pywt.waverec(coeffs, wavelet_obj)
    return out[:len(x)]


def rpy_to_rotation(roll, pitch, yaw):
    """Build a batch of ZYX intrinsic (yaw-pitch-roll) rotation matrices.

    Parameters:
        roll, pitch, yaw: Degree-valued arrays of equal length.

    Returns:
        Array of shape ``(N, 3, 3)`` mapping body vectors into the navigation
        frame.

    Example:
        R = rpy_to_rotation(df['AngleX(deg)'], df['AngleY(deg)'], df['AngleZ(deg)'])
    """
    r, p, y = np.radians(roll), np.radians(pitch), np.radians(yaw)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    rotation = np.zeros((len(r), 3, 3))
    rotation[:, 0, 0] = cy * cp
    rotation[:, 0, 1] = cy * sp * sr - sy * cr
    rotation[:, 0, 2] = cy * sp * cr + sy * sr
    rotation[:, 1, 0] = sy * cp
    rotation[:, 1, 1] = sy * sp * sr + cy * cr
    rotation[:, 1, 2] = sy * sp * cr - cy * sr
    rotation[:, 2, 0] = -sp
    rotation[:, 2, 1] = cp * sr
    rotation[:, 2, 2] = cp * cr
    return rotation


def remove_gravity(acc_xyz, angles, g_value=1.0):
    """Subtract the sensor-frame gravity projection from measured acceleration.

    The navigation-frame gravity vector ``[0, 0, g]`` is rotated into the body
    frame with ``R^T`` and subtracted, which is exactly the model used by the
    standalone ``gravity_removal.py`` script.

    Parameters:
        acc_xyz: ``(N, 3)`` measured acceleration.
        angles: ``(N, 3)`` roll / pitch / yaw in degrees (AngleX/Y/Z).
        g_value: Gravity magnitude in the acceleration unit (1.0 for g).

    Returns:
        ``(N, 3)`` linear acceleration in the same unit as the input.

    Example:
        a_lin = remove_gravity(df[ACC_COLS].to_numpy(float),
                               df[ANGLE_COLS].to_numpy(float), 1.0)
    """
    acc_xyz = np.asarray(acc_xyz, float)
    angles = np.asarray(angles, float)
    gravity_nav = np.array([0.0, 0.0, float(g_value)])
    gravity_body = np.einsum('nji,j->ni',
                             rpy_to_rotation(angles[:, 0], angles[:, 1],
                                             angles[:, 2]),
                             gravity_nav)
    return acc_xyz - gravity_body


def lowpass_gravity_estimate(acc_xyz, fs, cutoff_hz=0.5):
    """Estimate the gravity component of acceleration by heavy low-passing.

    Used only when ``CONFIG["step4_gravity"]["method"] == "lowpass"``; it does
    not need the fused angles, but it assumes the gesture is much faster than
    the gravity direction changes.

    Parameters:
        acc_xyz: ``(N, 3)`` measured acceleration.
        fs: Sampling rate in Hz.
        cutoff_hz: Low-pass cut-off used to isolate gravity.

    Returns:
        ``(N, 3)`` estimated gravity in the same unit as the input.

    Example:
        grav = lowpass_gravity_estimate(acc, 200.0, 0.5)
    """
    acc_xyz = np.asarray(acc_xyz, float)
    out = np.empty_like(acc_xyz)
    for axis in range(acc_xyz.shape[1]):
        out[:, axis] = butter_lowpass(acc_xyz[:, axis], fs, cutoff_hz,
                                      order=2, zero_phase=True)
    return out


def rotation_matrix_to_rpy(rotation):
    """Convert ZYX intrinsic rotation matrices back to roll/pitch/yaw degrees.

    Exact inverse of :func:`rpy_to_rotation` for the non-gimbal-lock case
    (|pitch| < 90 deg).

    Parameters:
        rotation: ``(N, 3, 3)`` rotation matrices mapping body to navigation.

    Returns:
        ``(N, 3)`` array of roll, pitch, yaw in degrees (order AngleX/Y/Z).

    Example:
        angles = rotation_matrix_to_rpy(rpy_to_rotation(10, -5, 30))
        # [[10, -5, 30]]
    """
    m = np.asarray(rotation, float)
    if m.ndim == 2:
        m = m[None, :, :]
    sin_pitch = np.clip(m[:, 2, 0], -1.0, 1.0)
    pitch = -np.arcsin(sin_pitch)
    roll = np.arctan2(m[:, 2, 1], m[:, 2, 2])
    yaw = np.arctan2(m[:, 1, 0], m[:, 0, 0])
    return np.degrees(np.stack([roll, pitch, yaw], axis=1))


def apply_bias_and_normalize(frame, cfg, acc_bias=None, gravity_g=None):
    """Remove the accel bias in the body frame, then normalise the attitude.

    Two sub-steps, in this order and for a reason:

    1. **bias** -- the bias is a constant of the device axes, so it is
       subtracted while the axes are still the raw device axes.
    2. **normalisation** -- ``R0`` is built from the mean attitude of the first
       ``ref_points`` samples and the whole group is rotated by ``R0``. The
       opening attitude of every repetition therefore becomes identity (gravity
       along +Z, yaw zero), which removes "how the device was held".

    Parameters:
        frame: One group DataFrame after the BLE repair.
        cfg: The full ``CONFIG`` dictionary.
        acc_bias: 3-element bias in g, or ``None`` to skip the subtraction.
        gravity_g: Gravity magnitude used by step 4 (``None`` -> CONFIG value).

    Returns:
        ``(frame, info)`` with per-group diagnostic numbers in ``info``.

    Example:
        frame, info = apply_bias_and_normalize(sub, CONFIG, bias, 1.005)
        info["attitude_normalized"]   # 1
    """
    info = {
        "acc_bias_applied": 0,
        "acc_bias_norm": 0.0,
        "attitude_normalized": 0,
        "norm_ref_roll": 0.0,
        "norm_ref_pitch": 0.0,
        "norm_ref_yaw": 0.0,
        "g_value_used": float(gravity_g) if gravity_g is not None else
        float(cfg["step4_gravity"].get("g_value", 1.0)),
    }
    if frame.empty:
        return frame, info

    # ---------------- step 0b: accel bias in the original frame -----------
    bias_cfg = cfg.get("step0b_acc_bias", {})
    if bias_cfg.get("enabled", True) and acc_bias is not None:
        bias = np.asarray(acc_bias, float).reshape(-1)
        if bias.size == 3 and np.all(np.isfinite(bias)):
            frame[ACC_COLS] = frame[ACC_COLS].to_numpy(float) - bias
            info["acc_bias_applied"] = 1
            info["acc_bias_norm"] = float(np.linalg.norm(bias))

    # ---------------- step 0c: attitude normalisation ----------------------
    norm_cfg = cfg.get("step0c_attitude_norm", {})
    if norm_cfg.get("enabled", True):
        points = max(1, int(norm_cfg.get("ref_points", 5)))
        angles = frame[ANGLE_COLS].to_numpy(float)
        reference = angles[:points].mean(axis=0)
        r0 = rpy_to_rotation(np.array([reference[0]]),
                             np.array([reference[1]]),
                             np.array([reference[2]]))[0]

        # The measured gravity satisfies a_body = R0^T g_nav at rest, so R0
        # (not R0^T) maps it back onto +Z; that is what makes step 4's
        # g_nav = [0, 0, g] assumption still hold after the rotation.
        frame[ACC_COLS] = (r0 @ frame[ACC_COLS].to_numpy(float).T).T
        if norm_cfg.get("rotate_gyro", True):
            frame[GYRO_COLS] = (r0 @ frame[GYRO_COLS].to_numpy(float).T).T

        if norm_cfg.get("rewrite_angles", True):
            rotations = rpy_to_rotation(angles[:, 0], angles[:, 1], angles[:, 2])
            # R'(t) = R(t) R0^T for every sample, then back to Euler angles.
            frame[ANGLE_COLS] = rotation_matrix_to_rpy(
                np.einsum("nij,kj->nik", rotations, r0))

        info["attitude_normalized"] = 1
        info["norm_ref_roll"] = float(reference[0])
        info["norm_ref_pitch"] = float(reference[1])
        info["norm_ref_yaw"] = float(reference[2])

    return frame, info


# ============================================================================
# Per-group pipeline
# ============================================================================
def apply_group_steps(sub, cfg, fs_ref, collect_stages=False,
                      acc_bias=None, gravity_g=None):
    """Run steps 0b/0c and 1-4 on one already-repaired action group.

    Parameters:
        sub: One group DataFrame (output of ``repair_ble_group``).
        cfg: The full ``CONFIG`` dictionary.
        fs_ref: Dataset-wide reference rate, used as the filter fallback.
        collect_stages: True to also return snapshots of the signal after each
            step (used for the comparison figure of one representative group).
        acc_bias: 3-element accelerometer bias (g) of this group's collector.
        gravity_g: Gravity magnitude measured for this group (``None`` -> the
            value in ``CONFIG["step4_gravity"]``).

    Returns:
        ``(frame, metrics)`` and, when ``collect_stages`` is True,
        ``(frame, metrics, stages)``. ``metrics`` is a flat dict of per-group
        numbers used for the aggregated report.

    Example:
        frame, metrics = apply_group_steps(groups[0][3], CONFIG, 203.0,
                                           acc_bias=bias, gravity_g=1.002)
    """
    frame = sub.copy()
    metrics = {}
    stages = {"t": frame['t_sec'].to_numpy(float)}
    fs_source = str(cfg["step2_lowpass"].get("fs_source", "reference")).lower()
    if fs_source == "per_group":
        fs = group_sample_rate(frame, fs_ref)
    else:
        fs = float(fs_ref)
    metrics["fs_used"] = float(fs)

    if collect_stages:
        stages["raw"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                         "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy(),
                         "acc_norm": np.linalg.norm(
                             frame[ACC_COLS].to_numpy(float), axis=1)}

    # ---------------- step 0b / 0c: bias + attitude normalisation ---------
    frame, correction = apply_bias_and_normalize(frame, cfg, acc_bias,
                                                 gravity_g)
    metrics.update(correction)
    if collect_stages:
        stages["s0"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                        "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy(),
                        "acc_norm": np.linalg.norm(
                            frame[ACC_COLS].to_numpy(float), axis=1)}

    # ---------------- step 1: median filter -------------------------------
    step1 = cfg["step1_median"]
    if step1.get("enabled", True):
        for col in add_angle_channels(step1.get("scope", "acc_gyro"),
                                      step1.get("filter_angle_channels", False)):
            x = frame[col].to_numpy(float)
            y = median_filter_signal(x, step1.get("window", 3))
            metrics[f"s1_absdelta_{col}"] = float(np.mean(np.abs(y - x)))
            metrics[f"s1_changed_{col}"] = float(np.mean(np.abs(y - x) > 0))
            frame[col] = y
    if collect_stages:
        stages["s1"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                        "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy()}

    # ---------------- step 2: low-pass / wavelet --------------------------
    step2 = cfg["step2_lowpass"]
    if step2.get("enabled", True):
        method = str(step2.get("method", "butter")).lower()
        channels = add_angle_channels(step2.get("scope", "acc_gyro"),
                                      step2.get("filter_angle_channels", False))
        for col in channels:
            x = frame[col].to_numpy(float)
            if method == "wavelet":
                wcfg = step2.get("wavelet", {})
                y = wavelet_denoise(x,
                                    wavelet=wcfg.get("wavelet", "db4"),
                                    level=wcfg.get("level", 4),
                                    mode=wcfg.get("mode", "soft"),
                                    threshold_scale=wcfg.get("threshold_scale", 1.0))
            else:
                bcfg = step2.get("butter", {})
                y = butter_lowpass(x, fs,
                                   cutoff_hz=bcfg.get("cutoff_hz", 15.0),
                                   order=bcfg.get("order", 4),
                                   zero_phase=bcfg.get("zero_phase", True))
            metrics[f"s2_residual_{col}"] = float(np.sqrt(np.mean((x - y) ** 2)))
            metrics[f"s2_sigma_{col}"] = float(np.std(x))
            frame[col] = y
    if collect_stages:
        stages["s2"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                        "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy()}

    # ---------------- step 3: mean (moving-average) pass ------------------
    step3 = cfg["step3_mean"]
    s3_method = str(step3.get("method", "mean")).lower()
    if step3.get("enabled", True):
        for col in step3.get("channels", []):
            if col not in frame.columns:
                continue
            x = frame[col].to_numpy(float)
            if s3_method == "median":
                y = median_filter_signal(x, step3.get("window", 3))
            else:
                y = mean_filter_signal(x, step3.get("window", 3))
            metrics[f"s3_absdelta_{col}"] = float(np.mean(np.abs(y - x)))
            metrics[f"s3_residual_{col}"] = float(np.sqrt(np.mean((x - y) ** 2)))
            metrics[f"s3_sigma_{col}"] = float(np.std(x))
            metrics[f"s3_changed_{col}"] = float(np.mean(np.abs(y - x) > 0))
            frame[col] = y
    if collect_stages:
        stages["s3"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                        "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy()}

    # ---------------- step 4: gravity removal -----------------------------
    step4 = cfg["step4_gravity"]
    if step4.get("enabled", True):
        acc_cols = list(step4.get("acc_columns", ACC_COLS))
        acc = frame[acc_cols].to_numpy(float)
        method = str(step4.get("method", "angles")).lower()
        if method == "lowpass":
            gravity = lowpass_gravity_estimate(
                acc, fs, step4.get("gravity_cutoff_hz", 0.5))
            linear = acc - gravity
        else:
            angles = frame[list(step4.get("angle_columns", ANGLE_COLS))] \
                .to_numpy(float)
            g_used = float(metrics.get("g_value_used",
                                       step4.get("g_value", 1.0)))
            metrics["g_value_used"] = g_used
            linear = remove_gravity(acc, angles, g_used)

        metrics["acc_norm_before"] = float(
            np.mean(np.linalg.norm(acc, axis=1)))
        metrics["acc_norm_after"] = float(
            np.mean(np.linalg.norm(linear, axis=1)))
        for i, col in enumerate(acc_cols):
            metrics[f"acc_mean_before_{col}"] = float(np.mean(acc[:, i]))
            metrics[f"acc_mean_after_{col}"] = float(np.mean(linear[:, i]))
            metrics[f"acc_std_before_{col}"] = float(np.std(acc[:, i]))
            metrics[f"acc_std_after_{col}"] = float(np.std(linear[:, i]))

        if step4.get("keep_raw_acc", False):
            for i, col in enumerate(acc_cols):
                frame[col.replace("(", "_raw(")] = acc[:, i]
        frame[acc_cols] = linear

    if collect_stages:
        stages["s4"] = {"AccX(g)": frame['AccX(g)'].to_numpy(float).copy(),
                        "GyroY(deg/s)": frame['GyroY(deg/s)'].to_numpy(float).copy(),
                        "acc_norm": np.linalg.norm(
                            frame[ACC_COLS].to_numpy(float), axis=1)}
        return frame, metrics, stages
    return frame, metrics


# ============================================================================
# Reporting / output
# ============================================================================
def print_banner(title):
    """Print a visual separator with the step title.

    Parameters:
        title: Text shown between the separator lines.

    Returns:
        None. Results are printed.

    Example:
        print_banner("step 1: 中值滤波")
    """
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def print_channel_table(title, values, unit, fmt="{:.4f}"):
    """Print one metric per channel as a compact aligned table.

    Parameters:
        title: Table caption.
        values: Mapping ``channel -> number``.
        unit: Unit string appended to the caption.
        fmt: Python format string applied to every number.

    Returns:
        None. Results are printed.

    Example:
        print_channel_table("step 2 被滤除成分 RMS", {"AccX(g)": 0.02}, "g")
    """
    if not values:
        return
    print(f"\n{title} ({unit})")
    for col, value in values.items():
        print(f"  {col:<16}{fmt.format(value)}")


def print_inference_notes():
    """Print the mandatory inference-time checklist.

    The cleaned CSV stores linear acceleration, so a model trained on it can
    only be used on inference data that went through the same gravity removal
    (and the same filters). This function makes that reminder impossible to
    miss in the console output.

    Returns:
        None. Results are printed.

    Example:
        print_inference_notes()
    """
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║  ⚠  推理时必须复现三件事：accel bias → R0 归一化 → 去重力            ║
╚══════════════════════════════════════════════════════════════════════╝
本脚本输出的 AccX/AccY/AccZ 依次做过：
    1) 原始系减 accel bias        a1 = a_raw - b        （b 见 _report.json）
    2) 姿态归一化                 a2 = R0 · a1         （R0 = 组首 5 点姿态均值）
    3) 去重力                     a3 = a2 - R'(t)^T·[0,0,g]
       R'(t) = R(t)·R0ᵀ，与 a2 是同一个旋转变换，所以重力仍落在 +Z。

所以推理阶段必须用同一份 bias 常数、同样的 R0 取法（组首若干点姿态均值）
和同样的去重力，否则模型输入会整体偏移、且不同次佩戴之间姿态不一致：
    1) 实时读 Acc/Gyro/Angle → Acc 减去该采集者的 bias；
    2) 用前 5 点的平均姿态构造 R0，Acc/Gyro 乘 R0（左乘）；
    3) 用 a - R'(t)^T·[0,0,g] 得到线性加速度；
    4) 再按训练时的顺序 中值 → 低通/小波 → 均值，最后才切窗送模型。
    （若训练用的是 zero_phase=True 的 filtfilt，推理端要么缓存整段做零相位，
      要么训练时就把 zero_phase 改为 False，保证两端一致性。）

bias 与 R0 都依赖"组"的定义：推理时也必须以一次完整手势的开头为组起点，
不能把连续流任意切段，否则 R0 参考点会落在动作中段。
""")


def plot_stage_comparison(stages, meta, path):
    """Draw raw vs each cleaning stage for one representative group.

    Parameters:
        stages: Dict of stage snapshots from ``apply_group_steps``.
        meta: Dict with ``group_id``, ``movement_id`` and ``n_samples``.
        path: Output PNG path.

    Returns:
        None. The figure is written to ``path``.

    Example:
        plot_stage_comparison(stages, {"group_id": 1}, "cleaning_steps.png")
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Dense 200 Hz traces get visually simplified into fake "staircases"
    # otherwise; accuracy matters more than plot speed here.
    matplotlib.rcParams['path.simplify'] = False

    setup_matplotlib_cjk()
    t = stages["t"]
    labels = [("raw", "原始", 0.35, 0.7), ("s0", "去偏+归一化", 0.5, 0.8),
              ("s1", "①中值", 0.6, 0.85),
              ("s2", "②低通/小波", 0.75, 0.9), ("s3", "③均值", 0.9, 1.0),
              ("s4", "④去重力", 1.0, 0.9)]

    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)

    for key, label, alpha, lw in labels:
        if key in stages:
            axes[0].plot(t, stages[key]["AccX(g)"], lw=lw, alpha=alpha,
                         label=label)
    axes[0].set_ylabel("AccX (g)")
    axes[0].legend(loc="upper right", fontsize=8, ncol=5)

    for key, label, alpha, lw in labels[:-1]:
        if key in stages:
            axes[1].plot(t, stages[key]["GyroY(deg/s)"], lw=lw, alpha=alpha,
                         label=label)
    axes[1].set_ylabel("GyroY (deg/s)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=4)

    if "raw" in stages and "s4" in stages:
        axes[2].plot(t, stages["raw"]["acc_norm"], lw=0.8, alpha=0.6,
                     label="|a| 原始（含重力）")
        axes[2].plot(t, stages["s4"]["acc_norm"], lw=0.9,
                     label="|a| 去重力后")
    axes[2].set_ylabel("|a| (g)")
    axes[2].set_xlabel("t (s)")
    axes[2].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"清洗流程逐级对比：动作组 {meta['group_id']} "
        f"(MovementId={meta['movement_id']}, {meta['n_samples']} 点)")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close(fig)


def write_groups_csv(frames, header, path):
    """Write action groups back to a blank-line separated CSV.

    The blank line between groups is the contract used by
    :func:`imu_common.read_raw_groups`; writing a single flat table would
    silently merge different gestures on reload.

    Parameters:
        frames: List of cleaned group DataFrames.
        header: Column order taken from the original CSV header.
        path: Destination CSV path.

    Returns:
        None. The file is written.

    Example:
        write_groups_csv(cleaned, header, "cleaned_imu.csv")
    """
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(header) + "\n")
        for frame in frames:
            present = [c for c in header if c in frame.columns]
            blocks = [frame[c].to_numpy() for c in present]
            for row in zip(*blocks):
                cells = []
                for value in row:
                    if isinstance(value, (int, np.integer)):
                        cells.append(str(int(value)))
                    elif isinstance(value, (float, np.floating)):
                        cells.append(f"{float(value):.6f}")
                    else:
                        cells.append(str(value))
                handle.write(",".join(cells) + "\n")
            handle.write("\n")


def jsonable(value):
    """Convert numpy scalars / arrays into plain JSON-serialisable objects.

    Parameters:
        value: Any object produced by the metrics or the config.

    Returns:
        A JSON-friendly equivalent (float, int, list, dict or the input).

    Example:
        jsonable(np.float64(1.5))   # 1.5
    """
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


# ============================================================================
# Entry point
# ============================================================================
def parse_args():
    """Parse the few command-line overrides of ``CONFIG``.

    Returns:
        ``argparse.Namespace`` with the override values.

    Example:
        args = parse_args()
        args.lowpass   # None (keep CONFIG) or "butter"/"wavelet"
    """
    parser = argparse.ArgumentParser(
        description="统一 IMU 清洗脚本：丢包插值 → 中值 → 低通/小波 → 均值 → 去重力")
    parser.add_argument("--path", default=None, help="输入 CSV，默认用 CONFIG")
    parser.add_argument("--out", default=None, help="输出 CSV，默认用 CONFIG")
    parser.add_argument("--group", type=int, default=None,
                        help="只清洗某个 MovementId 的组；默认全部")
    parser.add_argument("--lowpass", choices=["butter", "wavelet"],
                        default=None, help="临时切换第 2 步的方法")
    parser.add_argument("--time-axis", choices=["fill_only", "index_uniform"],
                        default=None, help="第 0 步的时间轴策略")
    parser.add_argument("--no-pre-clean", action="store_true",
                        help="跳过清洗前的时长/角速度异常组检测")
    parser.add_argument("--drop-gyro-outliers",
                        choices=["ask", "drop", "keep"], default=None,
                        help="角速度异常组：ask=询问（默认）/ drop=全部剔除 / keep=全部保留")
    parser.add_argument("--keep-duration-outliers", action="store_true",
                        help="保留时长异常组（等价 --duration-action keep）")
    parser.add_argument("--duration-action", choices=["ask", "drop", "keep"],
                        default=None,
                        help="时长异常组：ask=列出后询问（默认）/ drop=全部剔除 / keep=全部保留")
    parser.add_argument("--duration-mad", type=float, default=None,
                        help="时长异常 MAD z 阈值（默认 4.0）")
    parser.add_argument("--duration-min-seconds", type=float, default=None,
                        help="绝对最短时长保护（秒）；短于它的组一律标记异常")
    parser.add_argument("--duration-max-seconds", type=float, default=None,
                        help="绝对最长时长保护（秒）；长于它的组一律标记异常")
    parser.add_argument("--duration-min-groups", type=int, default=None,
                        help="某动作至少多少组才用该类自己的中位数/MAD（默认 8）")
    parser.add_argument("--duration-group-by",
                        choices=["MovementId", "global"], default=None,
                        help="时长统计按动作类别还是全局分布（默认 MovementId）")
    parser.add_argument("--gyro-mad", type=float, default=None,
                        help="角速度异常 MAD z 阈值（默认 4.0）")
    parser.add_argument("--gyro-limit", type=float, default=None,
                        help="角速度 p99 绝对上限 deg/s（默认 800）")
    parser.add_argument("--keep-lossy-groups", action="store_true",
                        help="step 0 丢包过多时保留整组（默认剔除）")
    parser.add_argument("--no-acc-bias", action="store_true",
                        help="跳过 step 0b：不在原始系减加速度零偏")
    parser.add_argument("--no-attitude-norm", action="store_true",
                        help="跳过 step 0c：不估重力、不做姿态归一化")
    parser.add_argument("--bias-window-seconds", type=float, default=None,
                        help="step 0b 静止窗长度（默认 0.2 s）")
    parser.add_argument("--subject-min-groups", type=int, default=None,
                        help="某采集者至少多少个合格静窗才用它的 bias（默认 5）")
    parser.add_argument("--no-figure", action="store_true", help="不画对比图")
    parser.add_argument("--dry-run", action="store_true",
                        help="只统计，不写任何文件")
    return parser.parse_args()


def main():
    """Run the full cleaning pipeline and write the configured outputs."""
    args = parse_args()
    cfg = copy.deepcopy(CONFIG)

    if args.path:
        cfg["io"]["input_csv"] = os.path.abspath(args.path)
    if args.out:
        cfg["io"]["output_csv"] = os.path.abspath(args.out)
        # Keep every artefact of one run together; otherwise a quick
        # ``--group 1 --out /tmp/x.csv`` run would silently overwrite the
        # report/figure of the previous full-dataset run.
        stem = os.path.splitext(cfg["io"]["output_csv"])[0]
        cfg["io"]["report_json"] = stem + "_report.json"
        cfg["io"]["figure_png"] = stem + "_steps.png"
    if args.lowpass:
        cfg["step2_lowpass"]["method"] = args.lowpass
    if args.time_axis:
        cfg["step0_ble"]["time_axis"] = args.time_axis
    if args.no_pre_clean:
        cfg["pre_clean"]["enabled"] = False
    if args.keep_duration_outliers:
        cfg["pre_clean"]["duration"]["action"] = "keep"
    if args.duration_action:
        cfg["pre_clean"]["duration"]["action"] = args.duration_action
    if args.duration_mad is not None:
        cfg["pre_clean"]["duration"]["mad_threshold"] = args.duration_mad
    if args.duration_min_seconds is not None:
        cfg["pre_clean"]["duration"]["hard_min_seconds"] = \
            args.duration_min_seconds
    if args.duration_max_seconds is not None:
        cfg["pre_clean"]["duration"]["hard_max_seconds"] = \
            args.duration_max_seconds
    if args.duration_min_groups is not None:
        cfg["pre_clean"]["duration"]["min_groups_for_stats"] = \
            args.duration_min_groups
    if args.duration_group_by:
        cfg["pre_clean"]["duration"]["group_by"] = args.duration_group_by
    if args.drop_gyro_outliers:
        cfg["pre_clean"]["gyro_shake"]["action"] = args.drop_gyro_outliers
    if args.gyro_mad is not None:
        cfg["pre_clean"]["gyro_shake"]["mad_threshold"] = args.gyro_mad
    if args.gyro_limit is not None:
        cfg["pre_clean"]["gyro_shake"]["abs_limit_dps"] = args.gyro_limit
    if args.keep_lossy_groups:
        cfg["step0_ble"]["drop_too_lossy"] = False
    if args.no_acc_bias:
        cfg["step0b_acc_bias"]["enabled"] = False
    if args.no_attitude_norm:
        cfg["step0c_attitude_norm"]["enabled"] = False
    if args.bias_window_seconds is not None:
        cfg["step0b_acc_bias"]["static_window_s"] = \
            args.bias_window_seconds
    if args.subject_min_groups is not None:
        cfg["step0b_acc_bias"]["subject_min_groups"] = \
            args.subject_min_groups
    if args.no_figure:
        cfg["io"]["figure_group_id"] = None

    started = time.time()
    print_banner("统一 IMU 清洗流程 clean_imu.py")
    print(f"输入文件 : {cfg['io']['input_csv']}")
    print(f"  {'pre_clean':<14}"
          f"{'启用' if cfg['pre_clean'].get('enabled', True) else '跳过'}")
    for key in ("step0_ble", "step0b_acc_bias", "step0c_attitude_norm",
                "step1_median", "step2_lowpass", "step3_mean",
                "step4_gravity"):
        enabled = cfg[key].get("enabled", True)
        print(f"  {key:<22}{'启用' if enabled else '跳过'}")

    # Load the whole file first: ``fs_ref`` must be a property of the dataset,
    # not of the --group filter, otherwise cleaning one action uses slightly
    # different filter coefficients than cleaning everything (202.33 vs
    # 202.80 Hz on data_1.csv, visible as ~1e-3 g differences).
    groups_all = load_groups(cfg["io"]["input_csv"])
    groups = groups_all
    if args.group is not None:
        groups = [g for g in groups_all if g[1] == int(args.group)]
    print()
    print_group_summary(groups)
    if not groups:
        print("没有可用数据，退出。")
        return

    fs_ref = estimate_reference_rate(groups_all)
    print(f"\n参考采样率 fs_ref = {fs_ref:.2f} Hz"
          f"（全网组中位：行数/时长；设备标称 {cfg['step0_ble']['fs_nominal']:.0f} Hz）")

    # ------------------------------------------------------- pre-clean -----
    # Bad groups are removed BEFORE step 0 can interpolate them: a gesture is
    # one atomic sample, so fixing it sample-wise would fabricate motion.
    rejected = []
    groups_input = list(groups)
    duration_drop, gyro_drop = set(), set()
    if cfg["pre_clean"].get("enabled", True):
        print_banner("pre-clean / 清洗前异常组检测（时长 + 角速度）")

        if cfg["pre_clean"]["duration"].get("enabled", True):
            duration_detail, duration_stats = detect_duration_outliers(
                groups, cfg["pre_clean"]["duration"])
            print_duration_report(duration_detail, duration_stats,
                                  cfg["pre_clean"]["duration"])
            duration_flagged = (duration_detail.loc[
                duration_detail["duration_outlier"]]
                if not duration_detail.empty else duration_detail)
            duration_drop = ask_drop_outliers(
                duration_flagged,
                str(cfg["pre_clean"]["duration"].get("action", "ask")),
                "时长异常",
                "--duration-action drop")
            for row in duration_flagged.itertuples(index=False):
                rejected.append({
                    "group_id": int(row.group_id),
                    "MovementId": int(row.MovementId),
                    "recording_id": int(row.recording_id),
                    "n_samples": int(row.n_samples),
                    "duration_s": round(float(row.duration_s), 6),
                    "gyro_p99_dps": "",
                    "gyro_max_dps": "",
                    "metric_z": round(float(row.dur_z), 3),
                    "loss_ratio": "",
                    "max_consecutive_missing": "",
                    "reason": "duration_outlier",
                    "dropped": int(int(row.group_id) in duration_drop),
                })
            dropped_text = (f" {sorted(duration_drop)}"
                            if duration_drop else "")
            print(f"\n时长过滤：剔除 {len(duration_drop)} 组{dropped_text}，"
                  f"剩余 {len(groups) - len(duration_drop)} 组。")
        else:
            print("时长异常检测已配置为跳过。")

        kept = [g for g in groups if int(g[0]) not in duration_drop]
        if cfg["pre_clean"]["gyro_shake"].get("enabled", True):
            gyro_detail, gyro_stats = detect_gyro_shake(
                kept, cfg["pre_clean"]["gyro_shake"])
            print_gyro_report(gyro_detail, gyro_stats,
                              cfg["pre_clean"]["gyro_shake"])
            if gyro_detail.empty:
                gyro_drop = set()
            else:
                gyro_flagged = gyro_detail[gyro_detail["gyro_outlier"]]
                gyro_drop = ask_drop_outliers(
                    gyro_flagged,
                    str(cfg["pre_clean"]["gyro_shake"].get("action", "ask")),
                    "角速度异常")
                for row in gyro_flagged.itertuples(index=False):
                    rejected.append({
                        "group_id": int(row.group_id),
                        "MovementId": int(row.MovementId),
                        "recording_id": int(row.recording_id),
                        "n_samples": int(row.n_samples),
                        "duration_s": "",
                        "gyro_p99_dps": round(float(row.gyro_p99), 3),
                        "gyro_max_dps": round(float(row.gyro_max), 3),
                        "metric_z": round(float(row.gyro_z), 3),
                        "loss_ratio": "",
                        "max_consecutive_missing": "",
                        "reason": "gyro_shake",
                        "dropped": int(int(row.group_id) in gyro_drop),
                    })
        else:
            print("角速度异常检测已配置为跳过。")

        groups = [g for g in kept if int(g[0]) not in gyro_drop]
        dropped_text = (f" {sorted(gyro_drop)}" if gyro_drop else "")
        print(f"角速度过滤：剔除 {len(gyro_drop)} 组{dropped_text}，"
              f"进入 step 0 的组数 {len(groups)}。")

    if not groups:
        print("\n所有组都被 pre-clean 剔除，退出。")
        return

    # ---------------------------------------------------------------- step 0
    print_banner("step 0 / 蓝牙丢包检测与线性插值")
    if not cfg["step0_ble"].get("enabled", True):
        print("已配置为跳过：不做丢包检测，直接使用原始样本。")
    else:
        print(f"判定口径：duration × fs_ref + 1 − 实到点数 > {cfg['step0_ble']['min_missing']}"
              f" 且缺失比例 > {cfg['step0_ble']['loss_threshold']:.1%} 才补点；"
              f"总缺失 ≥ {cfg['step0_ble']['drop_loss_threshold']:.0%}"
              f" 或单次连续缺失 > {cfg['step0_ble']['max_consecutive_missing']} 点时"
              f"{'剔除整组' if cfg['step0_ble'].get('drop_too_lossy', True) else '只报告不补'}；"
              f"组时长 < {cfg['step0_ble']['min_group_seconds']} s 不参与判定。")
        print("（不能按 dt > 1.5×周期判丢包：同一 BLE 包内 8 个样本共享时间戳，"
              "批间隔本来就是 30~60 ms；正常批间隔最多隐藏约 29 点。）")

    # ------------------------------------------------------- step 0b / 0c --
    # These two stages run per group, but the bias has to be estimated over
    # ALL groups of a collector first, hence the extra pass before the loop.
    bias_cfg = cfg["step0b_acc_bias"]
    norm_cfg = cfg["step0c_attitude_norm"]
    subject_of = segment_subjects(groups_all)
    bias_by_subject = {}
    gravity_by_group = {}
    gravity_by_subject = {}
    bias_records = []
    # Initialised here (not only inside the ``enabled`` branch) because the
    # report below reads these even when step 0b is skipped.
    subject_bias = {}
    bias_diag = {"subjects": {}, "global_bias": None, "global_candidates": 0}
    noise = {"sigma_gyro": np.zeros(3), "sigma_acc": np.zeros(3),
             "sigma_gyro_norm": float("nan"),
             "sigma_acc_norm": float("nan")}
    n_records, n_own = 0, 0

    if bias_cfg.get("enabled", True):
        print_banner("step 0b / 加速度零偏（原始系，按采集者汇总）")
        noise = estimate_noise_floor(groups)
        print(f"噪声底（由一阶差分 MAD 估计，慢动作无法抬高它）："
              f"σ_gyro = {noise['sigma_gyro_norm']:.3f} deg/s，"
              f"σ_acc = {noise['sigma_acc_norm']:.4f} g")
        print(f"静止窗 {bias_cfg['static_window_s']} s / 步长 "
              f"{bias_cfg['search_step_s']} s，在整组内滑窗搜索"
              "（不假设组开头静止，也不要求静止时长一致）")
        print(f"判据：|ω|RMS < max({bias_cfg['noise_sigma_mult']}σ_gyro, "
              f"{bias_cfg['motion_ratio']:.0%}·p90(组内|ω|))  且  "
              f"std(|a|) < max({bias_cfg['acc_std_sigma_mult']}σ_acc, "
              f"{bias_cfg['acc_std_floor_g']} g)  且  "
              f"|mean|a| − 1| < {bias_cfg['gravity_dev_max_g']} g")
        print("bias 用该窗姿态扣掉重力后求出：b = mean(a_win) − R(角度)ᵀ·[0,0,1]")
        if args.group is not None:
            print("⚠ 当前是 --group 子集运行：bias 只用该动作的组估计，"
                  "结果可能与全量运行略有不同（全量运行更稳）。")

        for group_id, mid, recording_id, sub in groups:
            repaired, info = repair_ble_group(sub, fs_ref, cfg["step0_ble"])
            if lossy_drop_reason(info, cfg["step0_ble"]) is not None:
                continue
            window = find_static_window(repaired, fs_ref, bias_cfg, noise)
            bias, g_norm = None, None
            if window is not None and window["ok"]:
                bias, g_norm = acc_bias_from_window(
                    repaired, window, bias_cfg.get("g_value", 1.0))
                low, high = bias_cfg.get("gravity_clamp_g", [0.85, 1.15])
                if not (float(low) <= g_norm <= float(high)):
                    g_norm = None
            subject_id = int(subject_of.get(int(group_id), 0))
            bias_records.append({
                "group_id": int(group_id),
                "subject_id": subject_id,
                "bias": bias,
                "g_norm": g_norm,
                "window_ok": bool(window is not None and window["ok"]),
            })
            if g_norm is not None:
                gravity_by_group[int(group_id)] = float(g_norm)

        subject_bias, bias_diag = aggregate_acc_bias(bias_records, bias_cfg)

        # Per-collector gravity magnitude: median of its own measured windows.
        buckets = {}
        for record in bias_records:
            if record["g_norm"] is not None:
                buckets.setdefault(record["subject_id"], []).append(
                    record["g_norm"])
        gravity_by_subject = {subject: float(np.median(values))
                              for subject, values in buckets.items()}

        counts, own = {}, {}
        for record in bias_records:
            subject = record["subject_id"]
            counts[subject] = counts.get(subject, 0) + 1
            own[subject] = own.get(subject, 0) + int(record["bias"] is not None)

        print(f"\n{'采集者':>6}{'组数':>6}{'合格静窗':>9}{'MAD剔除':>8}"
              f"{'bias_X':>10}{'bias_Y':>10}{'bias_Z':>10}  来源")
        for subject in sorted(counts):
            entry = bias_diag["subjects"].get(subject, {})
            if subject in subject_bias:
                value, source = subject_bias[subject], "本采集者"
            elif bias_diag["global_bias"] is not None:
                gap = entry.get("distance_to_global_g")
                tag = f"（偏离{gap:.3f} g）" if gap is not None else ""
                value, source = bias_diag["global_bias"], "全局回退" + tag
            else:
                value, source = np.zeros(3), "无(置0)"
            print(f"{subject:>6}{counts[subject]:>6}{own.get(subject, 0):>9}"
                  f"{int(entry.get('n_outliers', 0)):>8}"
                  f"{value[0]:>10.4f}{value[1]:>10.4f}{value[2]:>10.4f}"
                  f"  {source}")

        for subject in set(subject_of.values()):
            if subject in subject_bias:
                bias_by_subject[subject] = (subject_bias[subject], "subject")
            elif bias_diag["global_bias"] is not None:
                bias_by_subject[subject] = (bias_diag["global_bias"], "global")
            else:
                bias_by_subject[subject] = (np.zeros(3), "none")

        n_records = len(bias_records)
        n_own = sum(1 for record in bias_records if record["bias"] is not None)
        print(f"\n自有静窗 {n_own}/{n_records} 组"
              f"（{n_own / max(n_records, 1):.1%}）；"
              "其余组借用本采集者中位 bias（静止窗全程缺失时成立）。")
        if not subject_bias:
            print("⚠ 没有任何采集者达到最小合格组数，bias 只能置 0；"
                  "请放宽 step0b_acc_bias 的阈值。")
    else:
        print_banner("step 0b / 加速度零偏")
        print("已配置为跳过：原始系不再减 accel bias。")

    print_banner("step 0c / 重力估计 + 姿态归一化")
    if norm_cfg.get("enabled", True):
        ref_ms = 1000.0 * int(norm_cfg.get("ref_points", 5)) / fs_ref
        print(f"参考姿态 R0 = 组首 {norm_cfg.get('ref_points', 5)} 点姿态均值"
              f"（≈{ref_ms:.0f} ms，不要求静止，纯运动组同样可用）")
        print("整组左乘 R0：Acc"
              + (" + Gyro " if norm_cfg.get("rotate_gyro", True) else " ")
              + "旋转"
              + ("，AngleX/Y/Z 由 R(t)·R0ᵀ 重算"
                 if norm_cfg.get("rewrite_angles", True) else ""))
        clamp = bias_cfg.get("gravity_clamp_g", [0.85, 1.15])
        print(f"重力模长：优先用本组去偏后静窗 |a| 均值（限 {clamp[0]}–{clamp[1]} g），"
              "否则用本采集者中位值，最后回退 1.0 g")
    else:
        print("已配置为跳过：不估重力、不归一化姿态。")

    # -------------------------------------------------------------- main loop
    cleaned_frames, metric_rows = [], []
    inserted_total = 0
    groups_with_loss = 0
    groups_dropped_lossy = 0
    positive = []          # (group_id, loss_ratio, missing) for every group
    stages_snapshot, snapshot_meta = None, None

    for group_id, mid, recording_id, sub in groups:
        repaired, info = repair_ble_group(sub, fs_ref, cfg["step0_ble"])

        # A group counts as lossy from the moment it carries a positive
        # budget; "too_short" groups are excluded because their budget is
        # pure timestamp-quantisation noise.
        if info["status"] not in ("too_short", "disabled"):
            positive.append((group_id, info["loss_ratio"], info["missing"]))
        if info["status"] == "filled":
            groups_with_loss += 1
            inserted_total += info["filled"]

        drop_reason = lossy_drop_reason(info, cfg["step0_ble"])
        if drop_reason is not None:
            groups_dropped_lossy += 1
            rejected.append({
                "group_id": int(group_id),
                "MovementId": int(mid),
                "recording_id": int(recording_id),
                "n_samples": int(len(sub)),
                "duration_s": round(group_duration_seconds(sub), 6),
                "gyro_p99_dps": "",
                "gyro_max_dps": "",
                "metric_z": "",
                "loss_ratio": round(float(info["loss_ratio"]), 6),
                "max_consecutive_missing": int(
                    info.get("max_consecutive_missing", 0)),
                "reason": f"step0_{drop_reason}",
                "dropped": 1,
            })
            continue

        want_stages = (cfg["io"].get("figure_group_id") == group_id)
        subject_id = int(subject_of.get(int(group_id), 0))
        bias_value, bias_source = bias_by_subject.get(
            subject_id, (None, "disabled"))
        gravity_value = gravity_by_group.get(
            int(group_id), gravity_by_subject.get(subject_id, 1.0))
        if want_stages:
            frame, metrics, stages = apply_group_steps(
                repaired, cfg, fs_ref, collect_stages=True,
                acc_bias=bias_value, gravity_g=gravity_value)
            stages_snapshot = stages
            snapshot_meta = {"group_id": group_id, "movement_id": mid,
                             "n_samples": len(frame)}
        else:
            frame, metrics = apply_group_steps(
                repaired, cfg, fs_ref, acc_bias=bias_value,
                gravity_g=gravity_value)

        cleaned_frames.append(frame)
        metrics = dict(metrics)
        metrics.update({"group_id": group_id, "MovementId": mid,
                        "recording_id": recording_id,
                        "subject_id": subject_id,
                        "bias_source": bias_source,
                        "n_raw": len(sub), "n_clean": len(frame),
                        "ble_status": info["status"],
                        "ble_loss": info["loss_ratio"],
                        "ble_filled": info["filled"]})
        metric_rows.append(metrics)

    stats = pd.DataFrame(metric_rows).set_index("group_id")
    n_raw_total = int(stats["n_raw"].sum())
    n_clean_total = int(stats["n_clean"].sum())

    # ---------------------------------------------------------------- step 1
    print_banner("step 1 / 中值滤波（去尖刺）")
    if cfg["step1_median"].get("enabled", True):
        print(f"窗口 = {cfg['step1_median']['window']} 点，通道范围 = "
              f"{cfg['step1_median']['scope']}"
              f"（Angle 参与 = {cfg['step1_median'].get('filter_angle_channels', False)}）")
        delta = {c.replace("s1_absdelta_", ""): float(stats[c].mean())
                 for c in stats.columns if c.startswith("s1_absdelta_")}
        changed = {c.replace("s1_changed_", ""): float(stats[c].mean())
                   for c in stats.columns if c.startswith("s1_changed_")}
        print_channel_table("各通道平均改动量（|Δ|，单位同原通道）", delta, "原始单位")
        print_channel_table("各通道被改动的样本比例", changed, "%", fmt="{:.2%}")
    else:
        print("已配置为跳过：尖刺会保留，后续低通只会把它们摊开。")

    # ---------------------------------------------------------------- step 2
    print_banner(f"step 2 / {cfg['step2_lowpass'].get('method')} 去噪")
    if cfg["step2_lowpass"].get("enabled", True):
        method = cfg["step2_lowpass"]["method"]
        if method == "butter":
            bcfg = cfg["step2_lowpass"]["butter"]
            print(f"Butterworth {bcfg['order']} 阶，截止 {bcfg['cutoff_hz']} Hz，"
                  f"zero_phase={bcfg['zero_phase']}，"
                  f"fs 来源={cfg['step2_lowpass'].get('fs_source', 'reference')}"
                  f"（fs_ref = {fs_ref:.2f} Hz）")
        else:
            wcfg = cfg["step2_lowpass"]["wavelet"]
            print(f"小波 {wcfg['wavelet']}，{wcfg['level']} 层，{wcfg['mode']} 阈值，"
                  f"阈值系数 {wcfg['threshold_scale']}"
                  "（非因果，仅离线；实时推理需换回 butter）")
        residual = {c.replace("s2_residual_", ""): float(stats[c].mean())
                    for c in stats.columns if c.startswith("s2_residual_")}
        sigma = {c.replace("s2_sigma_", ""): float(stats[c].mean())
                 for c in stats.columns if c.startswith("s2_sigma_")}
        print_channel_table("被滤除成分的 RMS（各组平均）", residual, "原始单位")
        ratio = {c: residual.get(c, 0.0) / (sigma.get(c, 0.0) + 1e-12)
                 for c in residual}
        print_channel_table("被滤除成分占原始标准差比例", ratio, "%", fmt="{:.2%}")
    else:
        print("已配置为跳过：宽带噪声会全部进入特征。")

    # ---------------------------------------------------------------- step 3
    s3_cfg = cfg["step3_mean"]
    s3_method = str(s3_cfg.get("method", "mean")).lower()
    # Window duration in ms at the reference rate: also written to the report,
    # so it must exist even when the step is disabled.
    win_ms = 1000.0 * float(s3_cfg.get("window", 3)) / fs_ref
    print_banner(f"step 3 / {'均值' if s3_method != 'median' else '中值'}滤波"
                 f"（{', '.join(s3_cfg['channels'])}）")
    if s3_cfg.get("enabled", True):
        print(f"type={s3_method}，窗口 = {s3_cfg['window']} 点 ≈ {win_ms:.1f} ms"
              f"（fs_ref = {fs_ref:.2f} Hz）")
        delta3 = {c.replace("s3_absdelta_", ""): float(stats[c].mean())
                  for c in stats.columns if c.startswith("s3_absdelta_")}
        residual3 = {c.replace("s3_residual_", ""): float(stats[c].mean())
                     for c in stats.columns if c.startswith("s3_residual_")}
        sigma3 = {c.replace("s3_sigma_", ""): float(stats[c].mean())
                  for c in stats.columns if c.startswith("s3_sigma_")}
        print_channel_table("各通道平均改动量（|Δ|）", delta3, "原始单位")
        print_channel_table("被滤除成分的 RMS", residual3, "原始单位")
        ratio3 = {c: residual3[c] / (sigma3.get(c, 0.0) + 1e-12)
                  for c in residual3}
        print_channel_table("被滤除成分占本步输入标准差比例", ratio3, "%", fmt="{:.2%}")
        if s3_method == "median":
            changed3 = {c.replace("s3_changed_", ""): float(stats[c].mean())
                        for c in stats.columns if c.startswith("s3_changed_")}
            print_channel_table("各通道被改动的样本比例", changed3, "%", fmt="{:.2%}")
    else:
        print("已配置为跳过。")

    # ---------------------------------------------------------------- step 4
    print_banner("step 4 / 去重力分量")
    if cfg["step4_gravity"].get("enabled", True):
        method = cfg["step4_gravity"].get("method", "angles")
        g_mean = (float(stats["g_value_used"].mean())
                  if "g_value_used" in stats.columns
                  else float(cfg["step4_gravity"]["g_value"]))
        print(f"姿态来源 = {method}"
              + (f"（归一化后的 AngleX/Y/Z），g = {g_mean:.4f} g"
                 f"（逐组取去偏静窗 |a| 均值，未测到的组用采集者中位/1.0）"
                 if method != "lowpass" else
                 f"（加速度低通 {cfg['step4_gravity']['gravity_cutoff_hz']} Hz）"))
        print(f"\n|a| 均值：raw {stats['acc_norm_before'].mean():.4f} g → "
              f"linear {stats['acc_norm_after'].mean():.4f} g"
              f"（去重力后应明显下降；手势本身仍有动态加速度，所以不会是 0）")
        for col in cfg["step4_gravity"]["acc_columns"]:
            print(f"  {col}: 均值 {stats[f'acc_mean_before_{col}'].mean():+.4f} → "
                  f"{stats[f'acc_mean_after_{col}'].mean():+.4f} g,   "
                  f"标准差 {stats[f'acc_std_before_{col}'].mean():.4f} → "
                  f"{stats[f'acc_std_after_{col}'].mean():.4f} g")
        print("\n⚠ 推理时也必须做同样的去重力：模型看到的是线性加速度。"
              "把实时 Acc + Angle 传进 remove_gravity()，\n"
              "   否则输入分布会整体偏移最多 1 g（详见 CLEANING_GUIDE.md 第 8 节）。")
    else:
        print("⚠ 已配置为跳过：输出仍是含重力的原始加速度，"
              "下游特征与已训练模型将不一致！")

    # ------------------------------------------------------------ group stats
    print_banner("蓝牙链路健康度汇总")
    filled_groups = int((stats["ble_status"] == "filled").sum())
    too_lossy = groups_dropped_lossy
    no_loss = int((stats["ble_status"] == "no_loss").sum())
    too_short = int((stats["ble_status"] == "too_short").sum())
    ratios = [ratio for _, ratio, _ in positive]
    max_ratio = float(np.max(ratios)) if ratios else 0.0
    n_duration_flagged = sum(1 for row in rejected
                             if row["reason"] == "duration_outlier")
    n_gyro_flagged = sum(1 for row in rejected
                         if row["reason"] == "gyro_shake")
    print(f"输入组数 {len(groups_input)} → 保留 {len(stats)}："
          f"时长异常 {n_duration_flagged}（剔除 {len(duration_drop)}），"
          f"角速度异常 {n_gyro_flagged}（剔除 {len(gyro_drop)}），"
          f"丢包过多剔除 {too_lossy}")
    print(f"step 0 组数 {len(stats)}：判定无缺失 {no_loss}，已插值 {filled_groups}，"
          f"丢包过多剔除 {too_lossy}，组太短跳过 {too_short}")
    print(f"观测到的最大缺失比例 {max_ratio:.2%}"
          f"（补点阈值 {cfg['step0_ble']['loss_threshold']:.1%}）")
    print(f"累计插入样本 {inserted_total} 点（原始 {n_raw_total} 行 → 清洗后 "
          f"{n_clean_total} 行）")
    if filled_groups:
        print("注：插入点是线性插值近似值，不代表真实观测。")
    else:
        print("结论：没有达到可判定级别的丢包。BLE 时间戳被量化到约 30 ms，"
              "低于约 2%~3% 的缺失无法与量化噪声区分；\n"
              "      真实丢包明显时(>=5%)会自动触发插值。")
    print(f"时间轴策略: {cfg['step0_ble']['time_axis']}"
          + ("（已按 k/fs_ref 重建等间隔轴，样本值未改）"
             if cfg['step0_ble']['time_axis'] == 'index_uniform'
             else "（只补缺失点，保留原始时间戳）"))

    # ---------------------------------------------------------------- figure
    if cfg["io"].get("figure_group_id") is not None and not args.dry_run:
        if stages_snapshot is None:
            print(f"\n未找到动作组 {cfg['io']['figure_group_id']}，跳过对比图。")
        else:
            plot_stage_comparison(stages_snapshot, snapshot_meta,
                                  cfg["io"]["figure_png"])
            print(f"\n逐级对比图: {cfg['io']['figure_png']}")

    # ---------------------------------------------------------------- output
    if cfg["io"].get("save_csv", True) and not args.dry_run:
        header = pd.read_csv(cfg["io"]["input_csv"], nrows=0).columns \
            .str.strip().tolist()
        # Keep the header identical to the input file: group_id / recording_id
        # are re-derived by load_groups() from the blank-line order and from
        # the ProgramRuntime resets, so storing them would only duplicate.
        # Only the optional raw-acceleration backups are appended.
        derived = {'group_id', 't_sec', 'recording_id'}
        extra = [c for c in cleaned_frames[0].columns
                 if c not in header and c not in derived]
        write_groups_csv(cleaned_frames, header + extra,
                         cfg["io"]["output_csv"])
        print(f"清洗结果: {cfg['io']['output_csv']}"
              f"（列名与输入一致，保留空行分组，可用 load_groups() 直接读回）")

        rejected_csv = None
        if rejected:
            rejected_csv = os.path.splitext(cfg["io"]["output_csv"])[0] \
                + "_rejected.csv"
            pd.DataFrame(rejected).to_csv(rejected_csv, index=False,
                                          encoding="utf-8-sig")
            print(f"剔除/告警明细: {rejected_csv}")

        rejected_ids = {row["group_id"] for row in rejected
                        if row["dropped"]}
        report = {
            "input_csv": cfg["io"]["input_csv"],
            "output_csv": cfg["io"]["output_csv"],
            "n_groups_input": int(len(groups_input)),
            "n_groups_rejected": int(len(rejected_ids)),
            "n_groups": int(len(stats)),
            "n_rows_in": n_raw_total,
            "n_rows_out": n_clean_total,
            "reference_rate_hz": round(fs_ref, 3),
            "elapsed_sec": round(time.time() - started, 2),
            "pre_clean": {
                "duration_flagged": int(n_duration_flagged),
                "duration_dropped": int(len(duration_drop)),
                "gyro_flagged": int(n_gyro_flagged),
                "gyro_dropped": int(len(gyro_drop)),
                "rejected_csv": rejected_csv,
                "config": cfg["pre_clean"],
            },
            "step0": {
                "groups_no_loss": no_loss,
                "groups_filled": filled_groups,
                "groups_too_lossy": too_lossy,
                "groups_dropped_lossy": int(groups_dropped_lossy),
                "groups_too_short": too_short,
                "samples_inserted": int(inserted_total),
                "max_loss_ratio": max_ratio,
                "loss_threshold": cfg["step0_ble"]["loss_threshold"],
                "drop_loss_threshold": cfg["step0_ble"]["drop_loss_threshold"],
                "max_consecutive_missing": cfg["step0_ble"]["max_consecutive_missing"],
            },
            "step0b_acc_bias": {
                "enabled": bool(bias_cfg.get("enabled", True)),
                "noise_sigma_gyro_dps": (round(float(noise["sigma_gyro_norm"]), 4)
                                         if n_records else None),
                "noise_sigma_acc_g": (round(float(noise["sigma_acc_norm"]), 5)
                                      if n_records else None),
                "n_groups_total": int(n_records),
                "n_groups_with_own_window": int(n_own),
                "subject_bias_g": {str(k): jsonable(v)
                                   for k, v in subject_bias.items()},
                "global_bias_g": jsonable(bias_diag.get("global_bias")),
                "global_candidates": int(bias_diag.get("global_candidates", 0)),
                "group_bias_source": {
                    str(k): int((stats["bias_source"] == k).sum())
                    for k in stats["bias_source"].unique()
                } if "bias_source" in stats.columns else {},
                "diagnostics": {
                    "subjects": {
                        str(k): {kk: jsonable(vv)
                                 for kk, vv in entry.items()
                                 if kk != "kept_group_ids"}
                        for k, entry in bias_diag.get("subjects", {}).items()
                    },
                },
            },
            "step0c_attitude_norm": {
                "enabled": bool(norm_cfg.get("enabled", True)),
                "ref_points": int(norm_cfg.get("ref_points", 5)),
                "rotate_gyro": bool(norm_cfg.get("rotate_gyro", True)),
                "rewrite_angles": bool(norm_cfg.get("rewrite_angles", True)),
                "groups_with_measured_g": int(len(gravity_by_group)),
                "mean_g_value_used": (round(float(stats["g_value_used"].mean()), 5)
                                      if "g_value_used" in stats.columns else None),
                "mean_ref_roll_deg": (round(float(stats["norm_ref_roll"].mean()), 3)
                                      if "norm_ref_roll" in stats.columns else None),
                "mean_ref_pitch_deg": (round(float(stats["norm_ref_pitch"].mean()), 3)
                                       if "norm_ref_pitch" in stats.columns else None),
                "mean_ref_yaw_deg": (round(float(stats["norm_ref_yaw"].mean()), 3)
                                     if "norm_ref_yaw" in stats.columns else None),
            },
            "step1": {"window": cfg["step1_median"]["window"],
                      "scope": cfg["step1_median"]["scope"]},
            "step2": {"method": cfg["step2_lowpass"]["method"],
                      "params": cfg["step2_lowpass"].get(
                          cfg["step2_lowpass"]["method"], {})},
            "step3": {"method": s3_method,
                      "window": s3_cfg["window"],
                      "window_ms_at_fs_ref": round(win_ms, 2),
                      "channels": s3_cfg["channels"]},
            "step4": {"method": cfg["step4_gravity"]["method"],
                      "acc_norm_before": float(stats["acc_norm_before"].mean()),
                      "acc_norm_after": float(stats["acc_norm_after"].mean()),
                      "g_value_used": (float(stats["g_value_used"].mean())
                                       if "g_value_used" in stats.columns else None)},
            "config": cfg,
            "inference_notes": [
                "输出 AccX/Y/Z 已在原始系减掉采集者 accel bias，并用组首姿态 R0 归一化",
                "推理时必须用同一份 bias 常数和同样的 R0 规则（组首若干点姿态均值）",
                "输出 AccX/Y/Z 最后还去了重力（线性加速度），推理时也必须去重力",
                "推理时的滤波顺序必须与训练一致：中值 → 低通/小波 → 均值",
                "若训练用 zero_phase=True（filtfilt），推理需整段零相位或改为因果滤波",
            ],
        }
        with open(cfg["io"]["report_json"], "w", encoding="utf-8") as handle:
            json.dump(jsonable(report), handle, ensure_ascii=False, indent=2)
        print(f"运行报告: {cfg['io']['report_json']}")
    elif args.dry_run:
        print("\n--dry-run：未写任何文件。")

    print_inference_notes()
    print(f"\n总耗时 {time.time() - started:.1f} s")


if __name__ == "__main__":
    main()
