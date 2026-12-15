# augment_imu.py
"""IMU augmentation with a per-MovementId balanced method mix.

Pipeline position: run after cleaning (``cleaned_imu.csv``) and before
``sliding_window_features.py``.  The script keeps the blank-line group
structure, so every augmented block is still exactly one gesture execution.

Implemented augmentations (method key -> idea):
    jitter     additive white Gaussian noise scaled by the channel std,
    scale      one global amplitude factor per group (0.9..1.1),
    yaw        rotate acc/gyro around the gravity axis, angles stay consistent,
    stretch    crop a 90%-100% slice of the group and resample that slice to
               ``target`` seconds (default 2 s) on a fixed grid (default
               200 Hz) with linear interpolation,
    dropout    whole-channel or local sensor dropout (BLE / parse failures),
    biasdrift  gyro bias offset plus a slow linear drift.

Every method except ``stretch`` leaves the time axis untouched: nothing is
cropped, resampled or stretched, so those augmented blocks keep exactly the
same row count, timestamps and duration as their source group.  ``stretch`` is
the deliberate exception - it rebuilds the clock to ``target`` seconds on a
fixed ``fs`` grid, so its blocks have a different row count and duration.
Magnitude warping (magwarp) stays removed.

Fairness rule: for each MovementId the requested number of augmented copies
per group is multiplied by the number of groups, then the method quota is split
as evenly as possible.  Within one source group the methods with the most
remaining quota are used first, so a class never favours one augmentation.

Output:
    default  ``augmented_imu.csv``            augmented groups only,
    --merge  ``<source>_augmented.csv``       original groups + augmented ones.

Example:
    python augment_imu.py --counts "1=5,2=4,3=6" --default-count 3
    python augment_imu.py --counts-file counts.json --merge
"""
import argparse
import csv
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

from gravity_removal import rpy_to_R
from imu_common import (ACC_COLS, ANGLE_COLS, GYRO_COLS, load_groups,
                        read_raw_groups)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SIGNAL_COLS = ACC_COLS + GYRO_COLS
METHODS = ('jitter', 'scale', 'yaw', 'stretch', 'dropout', 'biasdrift')
TAG_COLS = ['aug_method', 'source_group_id']


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _wrap_deg(x):
    """Wrap degree values into ``[-180, 180)``.

    Parameters:
        x: Scalar or array of angles in degrees.

    Returns:
        Array with the same shape, wrapped into ``[-180, 180)``.

    Example:
        _wrap_deg(190.0)   # -170.0
    """
    return (np.asarray(x, dtype=float) + 180.0) % 360.0 - 180.0


def _gravity_body(sub):
    """Return the gravity direction expressed in the sensor (body) frame.

    ``AngleX/Y/Z`` are the fused roll/pitch/yaw angles, so the body-frame
    gravity is ``R^T @ [0, 0, 1]``.  Rotating a vector around this axis
    leaves gravity untouched, which is what makes the yaw augmentation
    label-preserving.

    Parameters:
        sub: One action group containing ``AngleX/Y/Z``.

    Returns:
        ``(N, 3)`` unit gravity vectors in the body frame, in g.

    Example:
        g_body = _gravity_body(groups[0][3])
    """
    ang = sub[ANGLE_COLS].to_numpy(float)
    R = rpy_to_R(ang[:, 0], ang[:, 1], ang[:, 2])
    return np.einsum('nji,j->ni', R, np.array([0.0, 0.0, 1.0]))


def _has_gravity(groups, mode='auto'):
    """Decide whether the input accelerometer already contains gravity.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        mode: ``auto`` compares the mean acceleration magnitude with 0.5 g,
            ``present`` / ``removed`` force the answer.

    Returns:
        True when gravity is still part of ``AccX/Y/Z``.

    Example:
        has_g = _has_gravity(load_groups('cleaned_imu.csv'))   # False
    """
    if mode == 'present':
        return True
    if mode == 'removed':
        return False
    mags = [np.linalg.norm(sub[ACC_COLS].to_numpy(float), axis=1).mean()
            for _, _, _, sub in groups]
    return bool(mags) and float(np.mean(mags)) > 0.5


# ---------------------------------------------------------------------------
# individual augmentations
# ---------------------------------------------------------------------------
def _aug_jitter(sub, rng, lo=0.03, hi=0.10):
    """Add white Gaussian noise proportional to each channel's std.

    Parameters:
        sub: One action group.
        rng: ``numpy.random.Generator``.
        lo, hi: Sigma ratio range relative to the channel std.

    Returns:
        Augmented copy of ``sub``.

    Example:
        noisy = _aug_jitter(seg, rng)
    """
    out = sub.copy()
    for col in SIGNAL_COLS:
        x = out[col].to_numpy(float)
        sigma = float(rng.uniform(lo, hi)) * float(x.std())
        if sigma > 0.0:
            out[col] = x + rng.normal(0.0, sigma, len(x))
    return out


def _aug_scale(sub, rng, lo=0.9, hi=1.1, has_gravity=False):
    """Multiply the dynamic signal by one random global factor.

    When the input still contains gravity, only the linear (gravity-free)
    part is scaled and gravity is added back, so ``|g|`` stays 1 g and a later
    gravity removal remains valid.  Angles are attitude, not amplitude, so
    they are left untouched.

    Parameters:
        sub: One action group.
        rng: ``numpy.random.Generator``.
        lo, hi: Allowed scale factor range.
        has_gravity: True when ``AccX/Y/Z`` still includes gravity.

    Returns:
        Augmented copy of ``sub``.

    Example:
        amp = _aug_scale(seg, rng, 0.9, 1.1, has_gravity=False)
    """
    out = sub.copy()
    s = float(rng.uniform(lo, hi))
    acc = out[ACC_COLS].to_numpy(float)
    if has_gravity:
        g_body = _gravity_body(out)
        acc = g_body + s * (acc - g_body)
    else:
        acc = s * acc
    out[ACC_COLS] = acc
    out[GYRO_COLS] = out[GYRO_COLS].to_numpy(float) * s
    return out


def _aug_yaw(sub, rng, max_deg=180.0):
    """Rotate the motion around the gravity axis and update the attitude.

    If the device is yawed by theta in the world frame, the same world vector
    read in the new body frame is ``v' = R_new^T R_old v`` with
    ``R_new = Rz(theta) R_old``.  Because ``Rz`` leaves ``[0, 0, 1]`` unchanged,
    the body-frame gravity direction is identical before and after the
    rotation: no fake attitude is invented and the label semantics survive.

    Parameters:
        sub: One action group containing ``AngleX/Y/Z``.
        rng: ``numpy.random.Generator``.
        max_deg: Yaw angle is sampled uniformly from ``[-max_deg, max_deg]``.

    Returns:
        Augmented copy of ``sub``.

    Example:
        rotated = _aug_yaw(seg, rng)
    """
    out = sub.copy()
    theta = float(rng.uniform(-max_deg, max_deg))

    ang = out[ANGLE_COLS].to_numpy(float)
    R_old = rpy_to_R(ang[:, 0], ang[:, 1], ang[:, 2])
    ang_new = ang.copy()
    ang_new[:, 2] = _wrap_deg(ang_new[:, 2] + theta)
    R_new = rpy_to_R(ang_new[:, 0], ang_new[:, 1], ang_new[:, 2])

    # M = R_new^T @ R_old maps body vectors of the old attitude to body
    # vectors of the yawed attitude for the same navigation-frame motion.
    M = np.einsum('nji,njk->nik', R_new, R_old)
    out[ACC_COLS] = np.einsum('nij,nj->ni', M,
                              out[ACC_COLS].to_numpy(float))
    out[GYRO_COLS] = np.einsum('nij,nj->ni', M,
                               out[GYRO_COLS].to_numpy(float))
    out[ANGLE_COLS] = ang_new
    return out


def _aug_dropout(sub, rng, p_whole=0.05, p_local=0.20):
    """Simulate whole-channel and short local sensor dropouts.

    Whole-channel dropout is deliberately rare; a high rate would teach the
    model to ignore that channel.  Local dropout replaces a short segment by
    zeros or by noise with the local high-frequency std, mimicking BLE packet
    loss and parse failures.

    Parameters:
        sub: One action group.
        rng: ``numpy.random.Generator``.
        p_whole: Probability of zeroing one channel for the whole group.
        p_local: Probability of zeroing/noising one short segment.

    Returns:
        Augmented copy of ``sub``.

    Example:
        dropped = _aug_dropout(seg, rng)
    """
    out = sub.copy()
    if rng.random() < p_whole:
        col = SIGNAL_COLS[int(rng.integers(0, len(SIGNAL_COLS)))]
        out[col] = 0.0
        return out

    if rng.random() < p_local:
        col = SIGNAL_COLS[int(rng.integers(0, len(SIGNAL_COLS)))]
        n = len(out)
        seg_len = max(1, int(round(n * float(rng.uniform(0.05, 0.15)))))
        start = int(rng.integers(0, max(1, n - seg_len + 1)))
        x = out[col].to_numpy(float).copy()
        if rng.random() < 0.5:
            x[start:start + seg_len] = 0.0
        else:
            diff = np.diff(x)
            sigma = float(np.std(diff) / np.sqrt(2.0)) if diff.size else 0.0
            centre = float(np.mean(x[start:start + seg_len]))
            x[start:start + seg_len] = centre + rng.normal(0.0, sigma, seg_len)
        out[col] = x
    return out


def _aug_stretch(sub, rng, lo=0.90, hi=1.00, target=2.0, fs=200.0):
    """Crop a 90%-100% slice of the group and resample it to ``target`` s.

    The slice (length = group length x U(lo, hi), starting at a random offset)
    is linearly interpolated onto the fixed grid ``t = 0, 1/fs, 2/fs, ...``
    that ends exactly at ``target`` seconds, so every block has
    ``round(target * fs) + 1`` rows (401 rows for 2 s at 200 Hz) regardless of
    the source length: a 1.9 s gesture is lightly stretched, a 4.8 s gesture
    compressed, a 0.2 s gesture stretched.

    The rate is a *fixed parameter*, never ``1 / median(dt)``: this dataset
    arrives in BLE batches, where the median timestamp gap is a ~0.04 ms
    intra-batch artefact and ``1 / median(dt)`` would wrongly report ~28 kHz
    (that bug produced 5.6e4-row blocks instead of 401).

    Values are linearly interpolated; ``AngleZ`` is unwrapped first so a
    +-180 deg crossing is not interpolated through zero.  ``t_sec`` and
    ``ProgramRuntime(s)`` are rebuilt as ``first + t_new`` so the block still
    describes one continuous action of exactly ``target`` seconds.

    Parameters:
        sub: One action group.
        rng: ``numpy.random.Generator``.
        lo, hi: Cropped slice length as a fraction of the source group length.
        target: Output duration in seconds.
        fs: Fixed output sampling rate in Hz (default 200, the device rate).

    Returns:
        Augmented copy of ``sub`` with a new row count and a new clock.

    Example:
        stretched = _aug_stretch(seg, rng, 0.9, 1.0, 2.0, 200.0)
        len(stretched)                                   # 401
        stretched['t_sec'].iloc[-1] - stretched['t_sec'].iloc[0]   # 2.0
    """
    fs = float(fs)
    if fs <= 0:
        raise ValueError('stretch 的输出采样率必须为正数')

    n_src = len(sub)
    keep = int(round(n_src * float(rng.uniform(lo, hi))))
    keep = min(max(keep, 2), n_src)
    start = int(rng.integers(0, n_src - keep + 1))
    src = sub.iloc[start:start + keep]

    if 't_sec' in src.columns:
        t_src = src['t_sec'].to_numpy(float)
    else:
        t_src = np.arange(keep, dtype=float) / fs
    # BLE bursts can repeat a timestamp; cumulative max keeps np.interp valid.
    t_src = np.maximum.accumulate(t_src - t_src[0])

    n_out = max(2, int(round(float(target) * fs)) + 1)
    t_new = np.arange(n_out, dtype=float) / fs

    # Repeat the first slice row to inherit non-signal metadata (DeviceName,
    # MacAddress, MovementId, timestamp), then refill every numeric column.
    out = src.iloc[np.zeros(n_out, dtype=int)].reset_index(drop=True)
    for col in SIGNAL_COLS:
        if col in out.columns:
            out[col] = np.interp(t_new, t_src, src[col].to_numpy(float))
    if all(c in out.columns for c in ANGLE_COLS):
        for col in ANGLE_COLS:
            y = src[col].to_numpy(float)
            if col == 'AngleZ(deg)':
                y = np.unwrap(y, period=360.0)
            y = np.interp(t_new, t_src, y)
            out[col] = _wrap_deg(y) if col == 'AngleZ(deg)' else y
    if 't_sec' in out.columns:
        out['t_sec'] = t_new
    if 'ProgramRuntime(s)' in out.columns:
        base = float(src['ProgramRuntime(s)'].iloc[0])
        out['ProgramRuntime(s)'] = base + t_new
    return out


def _aug_biasdrift(sub, rng, b_max=2.0, k_max=0.3, fs_nominal=200.0):
    """Add a per-axis gyro bias plus a slow linear bias drift.

    Different batches and temperatures shift the gyro zero point.  Injecting
    ``b(t) = b0 + k * t`` forces the model to rely on relative angular
    velocity changes instead of an absolute zero.

    Parameters:
        sub: One action group.
        rng: ``numpy.random.Generator``.
        b_max: Maximum absolute constant bias in deg/s.
        k_max: Maximum absolute drift slope in deg/s per second.
        fs_nominal: Fallback rate when ``t_sec`` is missing.

    Returns:
        Augmented copy of ``sub``.

    Example:
        biased = _aug_biasdrift(seg, rng)
    """
    out = sub.copy()
    if 't_sec' in out.columns:
        t = out['t_sec'].to_numpy(float)
    else:
        t = np.arange(len(out), dtype=float) / float(fs_nominal)
    t = t - t[0]
    for col in GYRO_COLS:
        b0 = float(rng.uniform(-b_max, b_max))
        k = float(rng.uniform(-k_max, k_max))
        out[col] = out[col].to_numpy(float) + b0 + k * t
    return out


def augment_group(sub, method, rng, cfg, has_gravity):
    """Dispatch one augmentation method for one action group.

    Parameters:
        sub: One action group (DataFrame).
        method: One key of :data:`METHODS`.
        rng: ``numpy.random.Generator``.
        cfg: Parsed CLI config namespace.
        has_gravity: True when ``AccX/Y/Z`` still includes gravity.

    Returns:
        Augmented copy of ``sub``.

    Example:
        aug = augment_group(seg, 'jitter', rng, args, False)
    """
    if method == 'jitter':
        return _aug_jitter(sub, rng, cfg.jitter_min, cfg.jitter_max)
    if method == 'scale':
        return _aug_scale(sub, rng, cfg.scale_min, cfg.scale_max, has_gravity)
    if method == 'yaw':
        return _aug_yaw(sub, rng, cfg.yaw_max)
    if method == 'stretch':
        return _aug_stretch(sub, rng, cfg.stretch_slice_min,
                            cfg.stretch_slice_max, cfg.stretch_target,
                            cfg.stretch_fs)
    if method == 'dropout':
        return _aug_dropout(sub, rng, cfg.dropout_p, cfg.local_dropout_p)
    if method == 'biasdrift':
        return _aug_biasdrift(sub, rng, cfg.bias_max, cfg.bias_drift_max)
    raise ValueError(f'未知增强方式: {method}')


# ---------------------------------------------------------------------------
# counts, planning and reporting
# ---------------------------------------------------------------------------
def _parse_counts(text):
    """Parse ``"1=5,2=4"`` into ``{1: 5, 2: 4}``.

    Parameters:
        text: Comma separated ``MovementId=count`` pairs.

    Returns:
        Dict of MovementId -> augmented copies per group.

    Example:
        _parse_counts('1=5, 3=2')   # {1: 5, 3: 2}
    """
    counts = {}
    for part in (text or '').split(','):
        part = part.strip()
        if not part:
            continue
        key, value = part.split('=')
        counts[int(key)] = int(value)
    return counts


def _load_counts_file(path):
    """Load a JSON/YAML counts file.

    Accepted shapes::

        {"default": 3, "counts": {"1": 5, "2": 4}}
        {"1": 5, "2": 4}

    Parameters:
        path: JSON or YAML file path.

    Returns:
        ``(default_or_None, counts_dict)``.

    Example:
        default, counts = _load_counts_file('counts.json')
    """
    with open(path, 'r', encoding='utf-8') as handle:
        if path.lower().endswith(('.yaml', '.yml')):
            import yaml
            data = yaml.safe_load(handle) or {}
        else:
            data = json.load(handle)

    if not isinstance(data, dict):
        raise ValueError('增强个数文件必须是字典结构')

    raw_counts = data.get('counts', data)
    counts = {}
    for key, value in raw_counts.items():
        if str(key) in ('default', 'counts'):
            continue
        counts[int(key)] = int(value)
    default = data.get('default')
    return (int(default) if default is not None else None), counts


def plan_methods(groups, counts, methods, rng):
    """Assign a balanced mix of methods to every augmented copy.

    For each MovementId the total number of copies is divided by the number
    of methods; the remainder is spread randomly.  Groups are then filled
    greedily with the methods that still have the largest remaining quota,
    which keeps the class-wide distribution even (max-min <= 1) and also
    maximises method diversity inside a single source group.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        counts: MovementId -> augmented copies per group.
        methods: Available method keys.
        rng: ``numpy.random.Generator``.

    Returns:
        ``(plan, by_mid)`` where ``plan[group_id]`` is the method list for that
        group and ``by_mid[movement_id]`` is the list of its group ids.

    Example:
        plan, by_mid = plan_methods(groups, {1: 5}, METHODS, rng)
    """
    plan = {}
    by_mid = {}
    for group_id, mid, _, _ in groups:
        by_mid.setdefault(mid, []).append(group_id)

    for mid, group_ids in by_mid.items():
        per_group = int(counts.get(mid, 0))
        if per_group <= 0:
            continue
        total = len(group_ids) * per_group
        base, remainder = divmod(total, len(methods))
        remaining = {m: base for m in methods}
        for method in rng.choice(methods, size=remainder, replace=False):
            remaining[str(method)] += 1

        for group_id in group_ids:
            chosen = []
            while len(chosen) < per_group:
                pool = [m for m in methods if m not in chosen] or list(methods)
                tie_break = {m: rng.random() for m in pool}
                pool.sort(key=lambda m: (-remaining[m], tie_break[m]))
                take = min(per_group - len(chosen), len(pool))
                chosen.extend(pool[:take])
            for method in chosen:
                remaining[method] -= 1
            plan[group_id] = chosen
    return plan, by_mid


def print_counts_table(groups, counts):
    """Print how many groups each MovementId has and how many copies are made.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        counts: MovementId -> copies per group.

    Returns:
        None. The table is printed.

    Example:
        print_counts_table(groups, {1: 5, 2: 3})
    """
    ids = sorted({mid for _, mid, _, _ in groups})
    print(f"{'MovementId':>12}{'组数':>8}{'每组合成':>10}"
          f"{'合成总数':>10}{'总行数':>10}{'组长中位':>10}")
    print('-' * 62)
    for mid in ids:
        lengths = [len(sub) for _, m, _, sub in groups if m == mid]
        per_group = int(counts.get(mid, 0))
        print(f"{mid:>12}{len(lengths):>8}{per_group:>10}"
              f"{len(lengths) * per_group:>10}{sum(lengths):>10}"
              f"{int(np.median(lengths)):>10}")
    per_mid_groups = {mid: sum(1 for _, m, _, _ in groups if m == mid)
                      for mid in ids}
    total_aug = sum(per_mid_groups[mid] * int(counts.get(mid, 0))
                    for mid in ids)
    print('-' * 62)
    print(f"{'合计':>12}{len(groups):>8}{'':>10}"
          f"{total_aug:>10}"
          f"{sum(len(sub) for _, _, _, sub in groups):>10}")


def print_method_balance(plan, by_mid, methods):
    """Print the method distribution per MovementId and verify evenness.

    Parameters:
        plan: Output of :func:`plan_methods`.
        by_mid: MovementId -> group ids.
        methods: Available method keys.

    Returns:
        Dict with the per-class method counts, suitable for JSON output.

    Example:
        dist = print_method_balance(*plan_methods(...), METHODS)
    """
    print("\n增强方式分布（每个 MovementId 内应尽量均匀）:")
    header = 'Mod' + ''.join(f'{m[:8]:>10}' for m in methods)
    print(header)
    print('-' * len(header))
    report = {}
    for mid in sorted(by_mid):
        counter = Counter(method for gid in by_mid[mid]
                          for method in plan.get(gid, []))
        if not sum(counter.values()):
            continue
        row = f'{mid:>3}' + ''.join(f'{counter.get(m, 0):>10}' for m in methods)
        values = [counter.get(m, 0) for m in methods]
        spread = max(values) - min(values)
        print(row + f'   (极差 {spread})')
        report[str(mid)] = {m: int(counter.get(m, 0)) for m in methods}
    return report


# ---------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------
def _write_augmented(handle, frame, header, method, source_group_id, tag):
    """Write one augmented group as a CSV block without its header.

    Parameters:
        handle: Open text file handle.
        frame: Augmented DataFrame.
        header: Original column order of the source file.
        method: Method key used for this copy.
        source_group_id: Group id in the source file.
        tag: When True, append ``aug_method`` and ``source_group_id``.

    Returns:
        None.

    Example:
        _write_augmented(fh, aug, header, 'jitter', 12, True)
    """
    out = frame[header].copy()
    if tag:
        out['aug_method'] = method
        out['source_group_id'] = int(source_group_id)
    out.to_csv(handle, index=False, header=False, lineterminator='\n',
               float_format='%.6f')


def write_outputs(out_path, groups, plan, rng, cfg,
                  has_gravity, header, raw_groups, tag=True, merge=False):
    """Write augmented groups (and originals when ``merge``) to CSV.

    Parameters:
        out_path: Destination CSV path.
        groups: Output of :func:`imu_common.load_groups`.
        plan: Output of :func:`plan_methods`.
        rng: ``numpy.random.Generator``.
        cfg: Parsed CLI config namespace.
        has_gravity: True when acceleration still includes gravity.
        header: Source column order.
        raw_groups: Output of :func:`imu_common.read_raw_groups`, used to copy
            the original blocks verbatim when merging.
        tag: When True, append the two tag columns.
        merge: Keep the original blocks before the augmented ones.

    Returns:
        ``(n_groups, n_rows)`` of the written augmented data.

    Example:
        write_outputs('aug.csv', groups, plan, rng, cfg, False, header,
                      raw, True, False)
    """
    write_header = list(header) + (TAG_COLS if tag else [])
    n_groups, n_rows = 0, 0

    with open(out_path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(write_header)

        if merge:
            for group_id, rows in raw_groups:
                if cfg.group is not None:
                    mid_idx = header.index('MovementId')
                    if int(float(rows[0][mid_idx])) != int(cfg.group):
                        continue
                for row in rows:
                    writer.writerow(row + (['none', str(group_id)] if tag else []))
                handle.write('\n')

        for group_id, mid, _, sub in groups:
            for method in plan.get(group_id, []):
                aug = augment_group(sub, method, rng, cfg, has_gravity)
                _write_augmented(handle, aug, header, method, group_id, tag)
                handle.write('\n')
                n_groups += 1
                n_rows += len(aug)

    return n_groups, n_rows


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def build_parser():
    """Create the command line parser.

    Returns:
        ``argparse.ArgumentParser``.

    Example:
        args = build_parser().parse_args(['--counts', '1=5'])
    """
    parser = argparse.ArgumentParser(
        description='对每个 MovementId 做均匀分布的多方式 IMU 数据增强。')
    parser.add_argument('--path', default=None,
                        help='输入 CSV；默认优先 cleaned_imu.csv，否则 data_1.csv')
    parser.add_argument('--out', default=None, help='输出 CSV 路径')
    parser.add_argument('--merge', action='store_true',
                        help='把增强组与原组写入同一个文件（默认只写增强组）')
    parser.add_argument('--group', type=int, default=None,
                        help='只处理某个 MovementId（便于抽样测试）')
    parser.add_argument('--counts', default=None,
                        help='每个动作每组的增强个数，如 "1=5,2=4,3=6"')
    parser.add_argument('--counts-file', default=None,
                        help='JSON/YAML 个数文件，可含 default 与 counts')
    parser.add_argument('--default-count', type=int, default=None,
                        help='未在 --counts 中指定的动作，每组增强个数（默认 3）')
    parser.add_argument('--methods', default=','.join(METHODS),
                        help='启用的增强方式，逗号分隔；默认全部')
    parser.add_argument('--min-rows', type=int, default=20,
                        help='短于该行数的组跳过（默认 20）')
    parser.add_argument('--seed', type=int, default=0, help='随机种子')
    parser.add_argument('--gravity', choices=['auto', 'present', 'removed'],
                        default='auto',
                        help='输入加速度是否仍含重力；默认自动判断')
    parser.add_argument('--no-tag', action='store_true',
                        help='不追加 aug_method / source_group_id 两列')
    parser.add_argument('--dry-run', action='store_true',
                        help='只统计并打印分配方案，不写文件')

    group = parser.add_argument_group('增强参数')
    group.add_argument('--jitter-min', type=float, default=0.03)
    group.add_argument('--jitter-max', type=float, default=0.10)
    group.add_argument('--scale-min', type=float, default=0.9)
    group.add_argument('--scale-max', type=float, default=1.1)
    group.add_argument('--yaw-max', type=float, default=180.0,
                       help='绕重力轴旋转 ±yaw_max 度（默认 180）')
    group.add_argument('--stretch-slice-min', type=float, default=0.90,
                       help='截取片段占原组行数的下限（默认 0.90）')
    group.add_argument('--stretch-slice-max', type=float, default=1.00,
                       help='截取片段占原组行数的上限（默认 1.00）')
    group.add_argument('--stretch-target', type=float, default=2.0,
                       help='拉伸后的时长（秒，默认 2.0）')
    group.add_argument('--stretch-fs', type=float, default=200.0,
                       help='拉伸后的固定输出采样率 Hz（默认 200）')
    group.add_argument('--dropout-p', type=float, default=0.05,
                       help='整通道失联概率')
    group.add_argument('--local-dropout-p', type=float, default=0.20,
                       help='局部失联概率')
    group.add_argument('--bias-max', type=float, default=2.0,
                       help='陀螺零偏上限 deg/s')
    group.add_argument('--bias-drift-max', type=float, default=0.3,
                       help='陀螺零偏漂移斜率上限 deg/s²')
    return parser


def main():
    """Run the balanced augmentation pipeline and save CSV + report.

    Returns:
        None. Files are written unless ``--dry-run`` is given.

    Example:
        main()   # equivalent to: python augment_imu.py --counts "1=5"
    """
    parser = build_parser()
    args = parser.parse_args()

    default_path = os.path.join(OUT_DIR, 'cleaned_imu.csv')
    if not os.path.exists(default_path):
        default_path = os.path.join(
            os.path.dirname(OUT_DIR), 'data_1.csv')
    path = args.path or default_path
    if not os.path.exists(path):
        parser.error(f'输入文件不存在: {path}')

    # ---- counts: file default < CLI --default-count < CLI --counts --------
    file_default, counts = (None, {})
    if args.counts_file:
        file_default, counts = _load_counts_file(args.counts_file)
    if args.default_count is not None:
        default_count = args.default_count
    elif file_default is not None:
        default_count = file_default
    else:
        default_count = 3
    counts.update(_parse_counts(args.counts))

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        parser.error(f'未知增强方式: {bad}；可选: {list(METHODS)}')

    header = pd.read_csv(path, nrows=0,
                         encoding='utf-8-sig').columns.str.strip().tolist()
    missing = [c for c in SIGNAL_COLS if c not in header]
    if missing:
        parser.error(f'输入文件缺少信号列: {missing}')
    if any(c in header for c in TAG_COLS):
        parser.error('输入文件已包含 aug_method/source_group_id 列，'
                     '请先使用原始清洗文件')

    groups = load_groups(path, group=args.group, min_rows=args.min_rows)
    if not groups:
        parser.error('没有可用的动作组')
    ids = sorted({mid for _, mid, _, _ in groups})
    for mid in ids:
        counts.setdefault(mid, default_count)

    # ---- method availability ---------------------------------------------
    if 'yaw' in methods and not all(c in header for c in ANGLE_COLS):
        print('警告: 输入没有 AngleX/Y/Z，yaw 增强不可用，已自动跳过。')
        methods.remove('yaw')
    if not methods:
        parser.error('没有可用的增强方式')

    has_gravity = _has_gravity(groups, args.gravity)
    print(f"输入: {path}")
    print(f"加速度含重力: {'是' if has_gravity else '否（已去重力）'}")
    print(f"可用增强方式 ({len(methods)}): {', '.join(methods)}")
    print(f"随机种子: {args.seed}\n")

    print("各 MovementId 的数据组统计:")
    print_counts_table(groups, counts)

    rng = np.random.default_rng(args.seed)
    plan, by_mid = plan_methods(groups, counts, methods, rng)
    method_report = print_method_balance(plan, by_mid, methods)

    total_aug = sum(len(v) for v in plan.values())
    print(f"\n计划生成 {total_aug} 个增强组 "
          f"（{len(groups)} 个源组）")

    if args.dry_run:
        print("dry-run: 未写任何文件。")
        return

    merge = bool(args.merge)
    if args.out:
        out_path = args.out
    elif merge:
        stem = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(OUT_DIR, f'{stem}_augmented.csv')
    else:
        out_path = os.path.join(OUT_DIR, 'augmented_imu.csv')
    if os.path.abspath(out_path) == os.path.abspath(path):
        parser.error('输出路径不能等于输入路径；请换 --out 或先备份原文件')

    raw_groups = read_raw_groups(path)
    tag = not args.no_tag
    n_groups, n_rows = write_outputs(
        out_path, groups, plan, rng, args, has_gravity,
        header, raw_groups, tag=tag, merge=merge)

    report = {
        'source': os.path.abspath(path),
        'output': os.path.abspath(out_path),
        'merge': merge,
        'seed': args.seed,
        'has_gravity': has_gravity,
        'methods': methods,
        'counts_per_group': {str(k): int(v) for k, v in sorted(counts.items())},
        'source_groups': {str(mid): len(gids) for mid, gids in by_mid.items()},
        'augmented_groups': n_groups,
        'augmented_rows': n_rows,
        'method_counts': method_report,
        'stretch': {
            'slice_fraction': [args.stretch_slice_min, args.stretch_slice_max],
            'target_sec': args.stretch_target,
            'output_fs_hz': args.stretch_fs,
            'rows_per_block': int(round(args.stretch_target * args.stretch_fs)) + 1,
        },
    }
    report_path = os.path.join(OUT_DIR, 'augmentation_report.json')
    with open(report_path, 'w', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)

    print(f"\n已写入 {n_groups} 个增强组 / {n_rows} 行: {out_path}")
    if merge:
        print("合并模式: 原组在前，增强组在后，均以空行分隔。")
    print(f"统计报告: {report_path}")
    print("提示: 增强组保持空行分组，可直接被 load_groups() 读回；"
          "tag 列可追踪来源与增强方式。")


if __name__ == '__main__':
    main()
