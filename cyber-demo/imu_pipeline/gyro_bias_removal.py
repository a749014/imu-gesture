# gyro_bias_removal.py
"""Estimate and subtract the static gyroscope / accelerometer bias.

The bias is taken as the mean of a static window, which assumes the user
keeps the sensor still for a moment. Re-estimate on every power cycle: bias
drifts with temperature and upload batch.

This module doubles as a LIBRARY for ``clean_imu.py``. Besides the original
gyro helpers it provides the accelerometer-bias helpers used right after the
BLE repair step:

* :func:`estimate_noise_floor` -- robust sensor noise floor (from first
  differences, so a slow gesture cannot inflate it),
* :func:`segment_subjects` -- split the file into collector blocks
  (``MovementId`` restarts at 1 for every new collector),
* :func:`find_static_window` -- adaptive search for the quietest 0.2 s window
  ANYWHERE inside a group (the start is not assumed to be static),
* :func:`acc_bias_from_window` -- turn that window into a 3-axis bias,
* :func:`aggregate_acc_bias` -- robust per-collector median with MAD outlier
  removal.

ACCELEROMETER SPECIFICS
-----------------------
At rest the accelerometer measures gravity plus bias, so the bias cannot be
read off directly::

    b = mean(a_static) - R(roll, pitch, yaw)^T . [0, 0, g]

The gravity DIRECTION must therefore be borrowed from the fused attitude
angles, while the MAGNITUDE is pinned to the nominal 1 g: from a single
orientation the bias component along gravity and the value of g are
indistinguishable (under-determined), so one of them has to be fixed.
"""
import argparse
import os

import numpy as np

from gravity_removal import rpy_to_R
from imu_common import (ACC_COLS, ANGLE_COLS, GYRO_COLS, aggregate_groups,
                        load_groups, print_group_summary)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def estimate_gyro_bias(df, static_seconds=3.0, verbose=True):
    """Return per-axis gyro bias from the first few static seconds.

    Parameters:
        df: DataFrame containing ``t_sec`` and the gyro columns. Only one
            recording should be passed: ``t_sec`` restarts at 0 per action
            group, so the "first few seconds" only make sense within a single
            group or recording.
        static_seconds: Length of the assumed static window at the start.
        verbose: Print the bias and the sanity-check standard deviation.

    Returns:
        ``pandas.Series`` of gyro bias in deg/s, indexed by gyro column name.

    Example:
        bias = estimate_gyro_bias(df, 3.0)
        clean = df[GYRO_COLS] - bias
    """
    t = df['t_sec'].to_numpy()
    mask = t < (np.nanmin(t) + static_seconds)
    bias = df.loc[mask, GYRO_COLS].mean()

    if verbose:
        print(f"用前 {static_seconds}s({int(mask.sum())} 个样本) 估计零偏:")
        print(bias.to_string())
        stds = df.loc[mask, GYRO_COLS].std()
        print("\n该时段标准差（应接近噪声水平，若偏大说明采样期间在动）:")
        print(stds.to_string())
        if (stds > 1.0).any():
            print("⚠ 提示：存在标准差 > 1 deg/s 的轴，零偏估计可能被运动污染。")
    return bias


def bias_per_group(sub, static_seconds=3.0):
    """Estimate the gyro bias from the opening static part of one action group.

    Each group starts from rest, so its first ``static_seconds`` are the only
    reliable static reference. Estimating on concatenated data would average
    motion into the bias.

    Parameters:
        sub: One action group DataFrame from :func:`load_groups`.
        static_seconds: Assumed static window length at the group start.

    Returns:
        Dict of ``{'bias_X': ..., 'bias_Y': ..., 'bias_Z': ...}``,
        ``'static_std_max'`` and the ``'static_seconds_used'`` actually seen.

    Example:
        metrics = bias_per_group(groups[0][3])
    """
    t = sub['t_sec'].to_numpy()
    mask = t < (np.nanmin(t) + static_seconds)
    window = sub.loc[mask, GYRO_COLS]
    if window.empty:
        return None
    values = {}
    for axis, col in zip('XYZ', GYRO_COLS):
        values[f'bias_{axis}'] = float(window[col].mean())
    values['static_std_max'] = float(window[GYRO_COLS].std().max())
    values['static_seconds_used'] = float(sub.loc[mask, 't_sec'].max())
    return values


# ============================================================================
# Accelerometer bias in the original (body) frame -- used by clean_imu.py
# ============================================================================
def estimate_noise_floor(groups):
    """Estimate the per-axis sensor noise floor from first differences.

    Motion is a low-frequency process, so the sample-to-sample difference is
    dominated by sensor noise. ``1.4826 * median(|diff|) / sqrt(2)`` is a
    robust sigma estimate that even a very fast gesture cannot inflate.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.

    Returns:
        Dict with ``sigma_gyro`` / ``sigma_acc`` (per-axis arrays) and
        ``sigma_gyro_norm`` / ``sigma_acc_norm`` (vector-norm scalars).

    Example:
        noise = estimate_noise_floor(groups)
        noise['sigma_gyro_norm']    # ~2.3 deg/s on merged_imu.csv
    """
    gyro_diffs, acc_diffs = [], []
    for _, _, _, sub in groups:
        if len(sub) < 3:
            continue
        gyro_diffs.append(np.diff(sub[GYRO_COLS].to_numpy(float), axis=0))
        acc_diffs.append(np.diff(sub[ACC_COLS].to_numpy(float), axis=0))
    if not gyro_diffs:
        return {"sigma_gyro": np.ones(3), "sigma_acc": np.full(3, 0.01),
                "sigma_gyro_norm": 3 ** 0.5, "sigma_acc_norm": 0.0173}

    dg = np.concatenate(gyro_diffs)
    da = np.concatenate(acc_diffs)
    sigma_gyro = 1.4826 * np.median(np.abs(dg), axis=0) / np.sqrt(2.0)
    sigma_acc = 1.4826 * np.median(np.abs(da), axis=0) / np.sqrt(2.0)
    return {
        "sigma_gyro": sigma_gyro,
        "sigma_acc": sigma_acc,
        "sigma_gyro_norm": float(np.linalg.norm(sigma_gyro)),
        "sigma_acc_norm": float(np.linalg.norm(sigma_acc)),
    }


def segment_subjects(groups):
    """Split the file into collector (subject) blocks.

    Every collector performs ``MovementId`` 1, 2, ... in order and the next
    collector starts again at 1, so a new subject begins exactly where
    ``MovementId`` returns to 1 after a different value. ``recording_id`` is
    NOT usable here: it only restarts when ``ProgramRuntime`` restarts and a
    recording can change in the middle of a collector's block.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`, in file order.

    Returns:
        Dict ``group_id -> subject_id`` (0-based, in file order).

    Example:
        subject_of = segment_subjects(groups)   # 10 subjects on merged_imu.csv
    """
    mapping = {}
    subject = 0
    previous = None
    for group_id, mid, _, _ in groups:
        mid = int(mid)
        if previous is not None and mid == 1 and previous != 1:
            subject += 1
        mapping[int(group_id)] = subject
        previous = mid
    return mapping


def find_static_window(sub, fs, cfg, noise):
    """Find the quietest short window anywhere inside one action group.

    The window is deliberately NOT restricted to the beginning: some captures
    start with the gesture already in progress, and different collectors hold
    still for different amounts of time before the first movement. Because the
    bias is a hardware constant, any motionless stretch of the group is an
    equally valid bias reference.

    Acceptance is adaptive: the thresholds are a multiple of the sensor noise
    floor AND a fraction of the group's own motion amplitude, so a fast
    gesture is not mistaken for rest merely because its quietest phase is
    slower than another collector's resting noise.

    Parameters:
        sub: One action group DataFrame (ideally after BLE repair).
        fs: Sampling rate in Hz.
        cfg: The ``CONFIG["step0b_acc_bias"]`` sub-dictionary.
        noise: Output of :func:`estimate_noise_floor`.

    Returns:
        Dict with ``start``/``stop`` sample indices, ``gyro_rms``,
        ``acc_std``, ``gravity_dev``, the two thresholds and ``ok``; or
        ``None`` when the group is shorter than one window.

    Example:
        win = find_static_window(sub, 202.4, CONFIG["step0b_acc_bias"], noise)
        win["ok"], win["gyro_rms"]
    """
    window = max(int(cfg.get("min_window_rows", 8)),
                 int(round(float(cfg.get("static_window_s", 0.2)) * fs)))
    step = max(1, int(round(float(cfg.get("search_step_s", 0.1)) * fs)))
    n = len(sub)
    if n < window:
        return None

    gyro_mag = np.linalg.norm(sub[GYRO_COLS].to_numpy(float), axis=1)
    acc_norm = np.linalg.norm(sub[ACC_COLS].to_numpy(float), axis=1)

    # Relative reference: how fast this particular group moves at all.
    motion_ref = float(np.percentile(gyro_mag, 90.0))
    gyro_thr = max(float(cfg.get("noise_sigma_mult", 4.0))
                   * float(noise["sigma_gyro_norm"]),
                   float(cfg.get("motion_ratio", 0.15)) * motion_ref)
    acc_thr = max(float(cfg.get("acc_std_sigma_mult", 3.0))
                  * float(noise["sigma_acc_norm"]),
                  float(cfg.get("acc_std_floor_g", 0.02)))
    dev_max = float(cfg.get("gravity_dev_max_g", 0.15))

    starts = list(range(0, n - window + 1, step))
    if starts[-1] != n - window:      # always test the trailing window
        starts.append(n - window)

    best = None
    for start in starts:
        seg = slice(start, start + window)
        gyro_rms = float(np.sqrt(np.mean(gyro_mag[seg] ** 2)))
        acc_std = float(np.std(acc_norm[seg]))
        gravity_dev = abs(float(np.mean(acc_norm[seg])) - 1.0)
        score = (gyro_rms / max(gyro_thr, 1e-9)
                 + acc_std / max(acc_thr, 1e-9)
                 + 2.0 * gravity_dev)
        if best is None or score < best["score"]:
            best = {"start": int(start), "stop": int(start + window),
                    "gyro_rms": gyro_rms, "acc_std": acc_std,
                    "gravity_dev": gravity_dev, "score": float(score)}

    best["gyro_thr"] = float(gyro_thr)
    best["acc_thr"] = float(acc_thr)
    best["ok"] = bool(best["gyro_rms"] < gyro_thr
                      and best["acc_std"] < acc_thr
                      and best["gravity_dev"] < dev_max)
    return best


def acc_bias_from_window(sub, window, g_value=1.0):
    """Turn one static window into a 3-axis accelerometer bias (in g).

    ``b = mean(a_window) - R(mean angles)^T . [0, 0, g]``. The attitude of
    the window itself is used, so the window may sit anywhere in the group.

    Parameters:
        sub: One action group DataFrame.
        window: Dict returned by :func:`find_static_window`.
        g_value: Nominal gravity magnitude in the acceleration unit (1.0 for g).

    Returns:
        ``(bias, gravity_norm)``: 3-element bias array and the mean |a| of the
        window (used later as the measured gravity magnitude).

    Example:
        bias, g_norm = acc_bias_from_window(sub, win, 1.0)
    """
    start, stop = int(window["start"]), int(window["stop"])
    acc_mean = sub[ACC_COLS].to_numpy(float)[start:stop].mean(axis=0)
    angles = sub[ANGLE_COLS].to_numpy(float)[start:stop].mean(axis=0)
    rotation = rpy_to_R(np.array([angles[0]]), np.array([angles[1]]),
                        np.array([angles[2]]))[0]
    gravity_body = rotation.T @ np.array([0.0, 0.0, float(g_value)])
    return acc_mean - gravity_body, float(np.linalg.norm(acc_mean))


def aggregate_acc_bias(records, cfg):
    """Pool per-group bias candidates into one bias per collector.

    Within a collector the bias is a constant hardware property, so the
    per-group estimates are summarised by their median, and groups whose
    estimate deviates by more than ``mad_threshold`` robust sigmas are
    discarded (a group that was not really still produces a large, isolated
    outlier).

    Parameters:
        records: List of dicts with ``group_id``, ``subject_id`` and ``bias``
            (``None`` when no usable static window was found).
        cfg: The ``CONFIG["step0b_acc_bias"]`` sub-dictionary.

    Returns:
        ``(subject_bias, diagnostics)``. ``subject_bias`` maps ``subject_id``
        to a 3-element array (only collectors with at least
        ``subject_min_groups`` kept groups and a plausible bias);
        ``diagnostics`` holds the pooled fallback bias and the per-collector
        statistics.

    Example:
        subject_bias, diag = aggregate_acc_bias(records, CONFIG["step0b_acc_bias"])
    """
    min_groups = int(cfg.get("subject_min_groups", 5))
    mad_thr = float(cfg.get("mad_threshold", 4.0))

    per_subject = {}
    for record in records:
        if record.get("bias") is None:
            continue
        per_subject.setdefault(int(record.get("subject_id", 0)), []).append(
            (int(record["group_id"]), np.asarray(record["bias"], float)))

    subject_bias = {}
    diagnostics = {"subjects": {}, "global_bias": None,
                   "global_candidates": 0}
    pooled = []

    for subject, items in sorted(per_subject.items()):
        values = np.array([value for _, value in items])
        median = np.median(values, axis=0)
        distance = np.linalg.norm(values - median, axis=1)
        scale = 1.4826 * float(np.median(distance))
        if scale > 1e-9:
            keep = distance <= mad_thr * scale
            if not keep.any():          # never drop everything
                keep = np.ones(len(values), dtype=bool)
        else:
            keep = np.ones(len(values), dtype=bool)

        kept_values = values[keep]
        kept_ids = [group_id for (group_id, _), flag in zip(items, keep)
                    if flag]
        pooled.append(kept_values)
        diagnostics["subjects"][int(subject)] = {
            "n_candidates": int(len(values)),
            "n_kept": int(len(kept_values)),
            "n_outliers": int((~keep).sum()),
            "median": median,
            "mad_scale": scale,
            "kept_group_ids": kept_ids,
        }
        if len(kept_values) >= min_groups:
            subject_bias[int(subject)] = np.median(kept_values, axis=0)

    if pooled:
        pooled_values = np.concatenate(pooled)
        diagnostics["global_bias"] = np.median(pooled_values, axis=0)
        diagnostics["global_candidates"] = int(len(pooled_values))

    # A collector whose median disagrees with the pooled median by an
    # implausible amount is contaminated (typical case: the whole collector
    # only has slow-motion windows, e.g. when the script is run with
    # ``--group`` so each collector contributes a single action class). Such a
    # collector falls back to the pooled value instead of shifting all of its
    # groups by a large wrong offset.
    limit = float(cfg.get("subject_outlier_g", 0.03))
    if diagnostics["global_bias"] is not None:
        for subject in sorted(diagnostics["subjects"]):
            entry = diagnostics["subjects"][subject]
            if subject not in subject_bias:
                continue
            gap = float(np.linalg.norm(subject_bias[subject]
                                       - diagnostics["global_bias"]))
            entry["distance_to_global_g"] = gap
            entry["rejected_vs_global"] = bool(limit > 0 and gap > limit)
            if entry["rejected_vs_global"]:
                del subject_bias[subject]

    return subject_bias, diagnostics


def main():
    """Estimate the gyro bias, subtract it and save the cleaned channels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    parser.add_argument('--static-seconds', type=float, default=3.0)
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    # Bias is a slow, temperature-driven property of the hardware and is not
    # tied to a particular gesture, so estimate it per group and then pool the
    # groups belonging to the same recording.
    stats = aggregate_groups(
        groups,
        lambda sub: bias_per_group(sub, args.static_seconds),
        columns=['bias_X', 'bias_Y', 'bias_Z', 'static_std_max'])
    if stats.empty:
        print("没有可用的数据组。")
        return

    bias_keys = ['bias_X', 'bias_Y', 'bias_Z']
    print(f"\n=== 按录制汇总零偏（每段录制 = ProgramRuntime 重置之间的数据）===")
    per_rec = stats[bias_keys].groupby(stats['recording_id']).agg(
        ['mean', 'std']) if 'recording_id' in stats else None
    if per_rec is not None:
        print(per_rec.round(4).to_string())
        print("\n同一段录制内各轴零偏标准差（越小说明整段是否稳定）:")
        print(stats[bias_keys].groupby(stats['recording_id']).std()
              .round(4).to_string())

    print("\n=== 各动作的平均零偏（动作之间应基本一致）===")
    by_mid = stats[bias_keys + ['static_std_max']].groupby(
        stats['MovementId']).mean()
    print(by_mid.round(4).to_string())

    polluted = int((stats['static_std_max'] > 1.0).sum())
    if polluted:
        print(f"\n⚠ {polluted}/{len(stats)} 个组的静止窗口标准差 > 1 deg/s，"
              "这些组的零偏估计可能被运动污染。")

    # Subtract each recording's own bias: the drift is a property of the
    # recording session, not of the action being performed.
    bias = stats[bias_keys].groupby(stats['recording_id']).mean()
    bias.columns = GYRO_COLS
    print("\n使用的零偏（按录制）:")
    print(bias.round(4).to_string())

    out = os.path.join(OUT_DIR, 'gyro_debiased.csv')
    with open(out, 'w', encoding='utf-8') as handle:
        handle.write(f"group_id,MovementId,recording_id,"
                     f"{','.join(GYRO_COLS)}\n")
        for group_id, mid, recording_id, sub in groups:
            clean = sub[GYRO_COLS] - bias.loc[recording_id].to_numpy()
            for row in clean.to_numpy(float):
                handle.write(f"{group_id},{mid},{recording_id},"
                             f"{row[0]:.6f},{row[1]:.6f},{row[2]:.6f}\n")
            handle.write("\n")
    print(f"\n已保存 {out}（保留空行分组，可直接用 load_groups() 读回）")


if __name__ == '__main__':
    main()
