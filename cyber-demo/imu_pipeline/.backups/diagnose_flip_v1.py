#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose an IMU that was worn reversed, using only the six raw channels.

The script never changes the input file and writes no CSV / PNG.  It prints a
console report that answers two questions:

* which *groups* (blank-line blank separated gesture executions) were recorded
  with a reversed sensor, and
* which *gesture classes* (``MovementId``) are affected, and how the sensor was
  flipped (which body axis).

Three independent detectors are combined:

1. **Class template correlation (main detector).**
   For every class a median template is built from all of its windows on a
   fixed 400-point grid.  Every window is then correlated (Pearson r) with its
   own class template on each of the six channels.  r ~ +1 means the channel
   keeps its normal shape, r ~ -1 means the channel is mirrored.  The sign
   pattern of the six channels identifies the flipped axis:

   ``normal``   ( +, +, +, +, +, + )
   ``flip_x``   ( +, -, -, +, -, - )   上下颠倒
   ``flip_y``   ( -, +, -, -, +, - )   左右装反
   ``flip_z``   ( -, -, +, -, -, + )   水平转半圈（前后装反）

   Any window whose six channels are all negative is not a rotation but a
   mirror; that means the label / the performed action is wrong.

   *Known blind spot*: if more than half of a class is flipped, the median
   template is flipped too and this detector goes blind.  Step 2 and 3 cover it.

2. **Session-level pooling (template + gravity signature).**
   A mounting error is not random per trial: it lasts for a whole recording.
   Windows are therefore aggregated over (class x recording) blocks.  Two
   features are pooled per block: the mean six-channel r, and the mean gravity
   vector (median of the raw accelerometer, which Pearson r throws away).
   A block is confirmed as flipped only when the dynamic shape *and* the static
   gravity direction agree on the same axis.  Pooling is also what makes the
   detector work for gesture classes whose motion does not excite x/y.

3. **kNN neighbour vote (cross-check).**
   Windows are z-scored per channel, projected on 50 PCA dimensions and joined
   with their 10 nearest neighbours.  A window whose neighbours mostly belong
   to another class is either label noise or a mirrored gesture.  Note: a large
   flipped block tends to be internally consistent, so its own windows remain
   each other's neighbours -- the report says so explicitly instead of pretending
   the check passed.

Usage
-----
    python diagnose_flip.py                  # uses INPUT_CSV below
    python diagnose_flip.py other.csv        # override the input path
"""
from __future__ import annotations

import sys

import numpy as np

import imu_common

# ---------------------------------------------------------------------------
# User-editable configuration (everything lives here)
# ---------------------------------------------------------------------------
INPUT_CSV = 'merged_imu.csv'      # <-- raw file to diagnose; edit me

N_GRID = 400                      # resample every group onto this many points
MIN_GROUP_ROWS = 40               # groups shorter than this are skipped

# Raw columns used as the six signals (order matters: acc x/y/z then gyro x/y/z).
CHANNEL_COLS = ['AccX(g)', 'AccY(g)', 'AccZ(g)',
                'GyroX(deg/s)', 'GyroY(deg/s)', 'GyroZ(deg/s)']
CHANNEL_SHORT = ['accX', 'accY', 'accZ', 'gyroX', 'gyroY', 'gyroZ']

# A channel whose class template varies less than this is treated as "no
# motion" and gets zero weight in the correlation vote.
NOISE_FLOOR = np.array([0.02, 0.02, 0.02, 2.0, 2.0, 2.0])

# A window is "static" (no gesture) when both energies stay below these.
STATIC_GYRO_DPS = 10.0            # mean |gyro| norm, deg/s
STATIC_ACC_G = 0.05               # mean per-axis acc std, g

R_STRONG = -0.5                   # per-window "this channel is mirrored"
R_SUSPECT = -0.3                  # per-window "suspicious"

MIN_BLOCK_WINDOWS = 8             # a (class x recording) block needs this many
BLOCK_MARGIN = 0.10               # best flip score must beat "normal" by this
BLOCK_VOTE = 0.50                 # and this share of windows must agree

GRAVITY_MIN_G = 0.25              # |g| below this carries no orientation info

KNN_K = 10                        # neighbours per window
PCA_DIMS = 50
PCA_FIT_MAX = 4000                # cap on windows used to fit the PCA
RANDOM_SEED = 0

HYPOTHESES = ('normal', 'flip_x', 'flip_y', 'flip_z')
# Expected correlation sign of each channel under every hypothesis.
HYP_SIGNS = {
    'normal': np.array([1, 1, 1, 1, 1, 1], dtype=float),
    'flip_x': np.array([1, -1, -1, 1, -1, -1], dtype=float),   # 上下颠倒
    'flip_y': np.array([-1, 1, -1, -1, 1, -1], dtype=float),   # 左右装反
    'flip_z': np.array([-1, -1, 1, -1, -1, 1], dtype=float),   # 水平转半圈
}
HYP_CN = {'normal': '正常', 'flip_x': '绕 x 轴翻转(上下颠倒)',
          'flip_y': '绕 y 轴翻转(左右装反)', 'flip_z': '绕 z 轴翻转(前后装反)'}
AXIS_CN = {0: 'x', 1: 'y', 2: 'z'}
# A 180-degree rotation about axis A flips the two *other* body axes.
ROT_FLIPPED_AXES = {'flip_x': (1, 2), 'flip_y': (0, 2), 'flip_z': (0, 1)}


# ---------------------------------------------------------------------------
# Loading / resampling
# ---------------------------------------------------------------------------
def build_windows(df, n_grid=N_GRID, min_rows=MIN_GROUP_ROWS):
    """Turn the tidy group DataFrame into fixed-length windows.

    Every blank-line group is an independent gesture execution, so it is
    resampled on its own row axis onto ``n_grid`` points.  The row index is used
    instead of the BLE timestamps because those carry packet-arrival jitter
    (intra-packet spacing is ~0.04 ms) and would deform the waveform.

    Parameters:
        df: DataFrame returned by ``imu_common._groups_to_frame``; it carries
            ``group_id``, ``MovementId``, ``recording_id`` and ``t_sec``.
        n_grid: number of samples per window.
        min_rows: groups with fewer rows than this are dropped.

    Returns:
        (windows, meta, skipped) where ``windows`` has shape (n, 6, n_grid),
        ``meta`` is a dict of aligned arrays (group_id, class_id, rec_id,
        rows, span_s) and ``skipped`` is the list of dropped group ids.

    Example:
        windows, meta, skipped = build_windows(df)
        windows.shape                     # (2496, 6, 400)
        meta['class_id'][:3]              # array([1, 1, 1])
    """
    group_ids, class_ids, rec_ids, rows_list, spans = [], [], [], [], []
    windows, skipped = [], []

    for gid, block in df.groupby('group_id', sort=True):
        if len(block) < min_rows:
            skipped.append(int(gid))
            continue
        signal = block[CHANNEL_COLS].to_numpy(float)
        if not np.isfinite(signal).all():
            skipped.append(int(gid))
            continue

        # Uniform resampling along the sample index keeps the shape intact.
        xp = np.arange(len(block), dtype=float)
        grid = np.linspace(0.0, xp[-1], n_grid)
        window = np.stack([np.interp(grid, xp, signal[:, k])
                           for k in range(signal.shape[1])])

        windows.append(window)
        group_ids.append(int(gid))
        class_ids.append(int(block['MovementId'].iloc[0]))
        rec_ids.append(int(block['recording_id'].iloc[0]))
        rows_list.append(len(block))
        spans.append(float(block['t_sec'].iloc[-1] - block['t_sec'].iloc[0]))

    meta = {
        'group_id': np.asarray(group_ids, dtype=int),
        'class_id': np.asarray(class_ids, dtype=int),
        'rec_id': np.asarray(rec_ids, dtype=int),
        'rows': np.asarray(rows_list, dtype=int),
        'span_s': np.asarray(spans, dtype=float),
    }
    windows = np.stack(windows) if windows else np.empty((0, 6, n_grid))
    return windows, meta, skipped


# ---------------------------------------------------------------------------
# Detector 1: class templates and per-channel correlation
# ---------------------------------------------------------------------------
def corr_with_template(windows, template):
    """Pearson correlation of every window with a template, per channel.

    Mean removal makes the correlation insensitive to a constant offset (the
    gravity term, a gyro bias) and sensitive only to the waveform shape.

    Parameters:
        windows: (n, 6, T) windows.
        template: (6, T) template.

    Returns:
        (n, 6) array of r values in [-1, 1].

    Example:
        r = corr_with_template(windows, template)
        r[0]                      # r of window 0 on all six channels
    """
    a = windows - windows.mean(axis=2, keepdims=True)
    b = template - template.mean(axis=1, keepdims=True)
    num = (a * b[None]).sum(axis=2)
    den = np.sqrt((a * a).sum(axis=2) * (b * b).sum(axis=1)[None])
    return num / np.maximum(den, 1e-12)


def window_energies(windows):
    """Measure how much motion each window contains.

    Parameters:
        windows: (n, 6, T) windows.

    Returns:
        (gyro_energy, acc_energy): mean |gyro| norm in deg/s and mean
        per-axis accelerometer std in g, both with shape (n,).

    Example:
        g, a = window_energies(windows)
        static = (g < 10) & (a < 0.05)
    """
    gyro_energy = np.linalg.norm(windows[:, 3:], axis=1).mean(axis=1)
    acc_energy = windows[:, :3].std(axis=2).mean(axis=1)
    return gyro_energy, acc_energy


def hypothesis_scores(r, weights):
    """Score each flip hypothesis against the per-channel correlations.

    A channel vote counts ``sign * r`` so that a channel that is mirrored
    exactly as the hypothesis predicts contributes a positive amount, while a
    channel that contradicts it contributes a negative amount.  Votes are
    weighted by how much that channel actually moves in the window, which stops
    noise-dominated channels from deciding the axis.

    Parameters:
        r: (n, 6) correlation of each window with its class template.
        weights: (n, 6) non-negative channel weights.

    Returns:
        dict hypothesis -> (n,) score; plus ``usable`` (n,) bool mask telling
        whether the window carried enough signal to be scored at all.

    Example:
        scores = hypothesis_scores(r, weights)
        best = max(HYPOTHESES, key=lambda h: scores[h].mean())
    """
    total = weights.sum(axis=1)
    usable = total > 0.5
    safe_total = np.maximum(total, 1e-9)
    scores = {name: (r * (HYP_SIGNS[name] * weights)).sum(axis=1) / safe_total
              for name in HYPOTHESES}
    return scores, usable


def classify_window(r, weights):
    """Apply the strict per-window sign rules of the report.

    Parameters:
        r: (6,) correlations of one window.
        weights: (6,) channel weights; a channel with zero weight cannot
            contribute evidence because it has no motion.

    Returns:
        One of 'flip_x', 'flip_y', 'flip_z', 'mirror_all', 'suspect',
        'normal'.  'mirror_all' (all six channels negative) is physically
        impossible for a 180-degree rotation and means the performed action or
        the label is wrong.

    Example:
        classify_window(np.array([-0.8, -0.7, 0.6, -0.7, -0.5, 0.5]),
                        np.ones(6))        # 'flip_z'
    """
    active = weights > 0
    neg = (r <= R_STRONG) & active
    if neg.all():
        return 'mirror_all'
    ax, ay, az = r[0], r[1], r[2]
    can_x = active[0] and ax >= 0
    can_y = active[1] and ay >= 0
    can_z = active[2] and az >= 0
    if active[0] and active[1] and ax <= R_STRONG and ay <= R_STRONG and can_z:
        return 'flip_z'
    if active[1] and active[2] and ay <= R_STRONG and az <= R_STRONG and can_x:
        return 'flip_x'
    if active[0] and active[2] and ax <= R_STRONG and az <= R_STRONG and can_y:
        return 'flip_y'
    if neg.any() or ((r <= R_SUSPECT) & active).any():
        return 'suspect'
    return 'normal'


# ---------------------------------------------------------------------------
# Detector 2: gravity signature (orientation of the sensor)
# ---------------------------------------------------------------------------
def gravity_vectors(windows):
    """Estimate the static gravity direction of every window.

    The median of the raw accelerometer over a gesture is dominated by gravity,
    because hand motion is symmetric around it.  This vector ignores the
    waveform shape and therefore stays valid for static classes and for
    gesture classes whose motion does not excite x/y.

    Parameters:
        windows: (n, 6, T) windows.

    Returns:
        (n, 3) gravity estimate in g.

    Example:
        g = gravity_vectors(windows)
        g.mean(axis=0)            # session attitude, e.g. [0.1, 0.5, 0.8]
    """
    return np.median(windows[:, :3], axis=2)


def gravity_flip_axes(block_g, ref_g, min_g=GRAVITY_MIN_G):
    """Find the body axes whose gravity component changed sign.

    A component only counts when both the block and the reference are clearly
    non-zero; a component that is merely near zero is a posture change, not a
    flip.

    Parameters:
        block_g: (3,) mean gravity of the block.
        ref_g: (3,) reference (class consensus) gravity.
        min_g: minimum |component| in g for a sign test.

    Returns:
        Set of flipped body axes as ints (0=x, 1=y, 2=z).

    Example:
        gravity_flip_axes([0.0, -0.8, 0.5], [0.1, 0.5, 0.8])   # {1}
    """
    flipped = set()
    for axis in range(3):
        if (abs(block_g[axis]) >= min_g and abs(ref_g[axis]) >= min_g
                and np.sign(block_g[axis]) != np.sign(ref_g[axis])):
            flipped.add(axis)
    return flipped


def gravity_consistent(flipped_axes, hypothesis):
    """Check whether the reversed gravity components fit a flip hypothesis.

    Only one gravity component is often usable (the other two can be close to
    zero), so the test is "every reversed component must be one that the
    hypothesis predicts", not "the set must equal the hypothesis".

    Parameters:
        flipped_axes: set of body axes with reversed gravity, e.g. {1}.
        hypothesis: one of 'flip_x', 'flip_y', 'flip_z'.

    Returns:
        True when at least one component reversed and all reversed components
        are predicted by the hypothesis.

    Example:
        gravity_consistent({1}, 'flip_z')      # True  (z-flip reverses x and y)
        gravity_consistent(set(), 'flip_z')    # False (no evidence)
    """
    if not flipped_axes or hypothesis not in ROT_FLIPPED_AXES:
        return False
    return flipped_axes <= set(ROT_FLIPPED_AXES[hypothesis])


# ---------------------------------------------------------------------------
# Detector 3: PCA + kNN neighbour vote
# ---------------------------------------------------------------------------
def pca_knn(windows, labels, k=KNN_K, dims=PCA_DIMS, fit_max=PCA_FIT_MAX,
            seed=RANDOM_SEED):
    """Project the windows with PCA and return each window's k neighbours.

    Implemented with numpy only (eigen-decomposition of the ``fit_max``-sized
    Gram matrix) so the runtime is predictable and no extra package is needed.

    Parameters:
        windows: (n, 6, T) windows.
        labels: (n,) integer class labels.
        k: number of neighbours.
        dims: number of PCA components to keep.
        fit_max: number of windows used to fit the PCA basis.
        seed: random seed for the PCA fitting subsample.

    Returns:
        (neighbours, projection): ``neighbours`` has shape (n, k) and holds
        neighbour indices; ``projection`` has shape (n, min(dims, ...)).

    Example:
        nn, proj = pca_knn(windows, meta['class_id'])
        own = (labels[nn] == labels[:, None]).mean(axis=1)   # 0..1
    """
    n = len(windows)
    if n == 0:
        return np.zeros((0, k), dtype=int), np.zeros((0, dims))

    # Per-channel standardisation: otherwise acc (g) dominates gyro (deg/s).
    z = (windows - windows.mean(axis=2, keepdims=True)) \
        / (windows.std(axis=2, keepdims=True) + 1e-6)
    features = z.reshape(n, -1)
    features = features - features.mean(axis=0)

    rng = np.random.default_rng(seed)
    fit_idx = (np.arange(n) if n <= fit_max
               else np.sort(rng.choice(n, fit_max, replace=False)))
    sample = features[fit_idx]
    gram = sample @ sample.T
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(eigvals)[::-1]
    keep = order[:min(dims, n - 1, len(order))]
    keep = keep[eigvals[keep] > 1e-8]
    if len(keep) == 0:
        return np.zeros((n, 0), dtype=int), np.zeros((n, 0))

    basis = sample.T @ eigvecs[:, keep] / np.sqrt(eigvals[keep])
    projection = features @ basis

    k = max(1, min(k, n - 1))
    neighbours = np.zeros((n, k), dtype=int)
    proj_sq = (projection ** 2).sum(axis=1)
    chunk = max(64, min(512, n))
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        d2 = proj_sq[start:stop, None] + proj_sq[None, :] \
            - 2.0 * (projection[start:stop] @ projection.T)
        rows = np.arange(stop - start)
        d2[rows, np.arange(start, stop)] = np.inf          # drop self
        neighbours[start:stop] = np.argpartition(d2, k - 1, axis=1)[:, :k]
    return neighbours, projection


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def fmt_vec(values, digits=2):
    """Format a numeric vector as a compact comma separated string.

    Parameters:
        values: iterable of numbers.
        digits: decimals to keep.

    Returns:
        String such as ``'-0.24,-0.09,+0.12'``.

    Example:
        fmt_vec([-0.24, -0.09, 0.12])     # '-0.24,-0.09,+0.12'
    """
    return ','.join(f'{v:+.{digits}f}' for v in np.asarray(values).ravel())


def group_ranges(group_ids):
    """Compress sorted group ids into readable ranges.

    Parameters:
        group_ids: 1-D array of group ids.

    Returns:
        String such as ``'952-968, 979-1018'``.

    Example:
        group_ranges([1, 2, 3, 7])        # '1-3, 7'
    """
    ids = np.sort(np.asarray(group_ids, dtype=int))
    if len(ids) == 0:
        return '-'
    pieces = []
    start = prev = int(ids[0])
    for value in ids[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
            continue
        pieces.append(f'{start}' if start == prev else f'{start}-{prev}')
        start = prev = value
    pieces.append(f'{start}' if start == prev else f'{start}-{prev}')
    return ', '.join(pieces)


def print_header(path, meta, skipped, windows):
    """Print the data inventory block of the report."""
    classes = np.unique(meta['class_id'])
    print('=' * 78)
    print(' IMU 戴反诊断（只用原始 6 路信号：AccX/Y/Z + GyroX/Y/Z）')
    print(f' 输入文件: {path}')
    print('=' * 78)
    print(f'总组数: {len(meta["group_id"]) + len(skipped)}   '
          f'有效组: {len(meta["group_id"])}   '
          f'跳过(行数<{MIN_GROUP_ROWS}): {len(skipped)}')
    if skipped:
        print(f'  跳过的组号: {group_ranges(skipped)}')
    print(f'类别: {classes.min()}..{classes.max()}   '
          f'录制段: {len(np.unique(meta["rec_id"]))}   '
          f'网格: {windows.shape[2]} 点/组')

    gyro_energy, acc_energy = window_energies(windows)
    print('\n每类组数 / 运动强度（判断该类能不能用模板法）:')
    for cls in classes:
        mask = meta['class_id'] == cls
        tag = ''
        if (gyro_energy[mask].mean() < STATIC_GYRO_DPS
                and acc_energy[mask].mean() < STATIC_ACC_G):
            tag = '  <- 静态类，无动态波形'
        print(f'  类{cls:2d}: {mask.sum():4d} 组  '
              f'|gyro|={gyro_energy[mask].mean():6.1f} dps  '
              f'acc动态={acc_energy[mask].mean():.3f} g{tag}')


def main(argv=None):
    """Run the whole diagnosis and print the report.

    Parameters:
        argv: optional command line arguments (the first one may be an input
            CSV path overriding ``INPUT_CSV``).

    Returns:
        Process exit code (0 on success).

    Example:
        main(['merged_imu.csv'])
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    path = argv[0] if argv else INPUT_CSV

    # ---- load -------------------------------------------------------------
    groups = imu_common.read_raw_groups(path)
    frame = imu_common._groups_to_frame(groups, path)
    windows, meta, skipped = build_windows(frame)
    if len(windows) == 0:
        print('没有可用的动作组，退出。')
        return 1

    print_header(path, meta, skipped, windows)

    class_ids = meta['class_id']
    rec_ids = meta['rec_id']
    group_ids = meta['group_id']
    classes = np.unique(class_ids)

    gyro_energy, acc_energy = window_energies(windows)
    static = (gyro_energy < STATIC_GYRO_DPS) & (acc_energy < STATIC_ACC_G)

    # ---- detector 1: template correlation ---------------------------------
    templates, template_std = {}, {}
    for cls in classes:
        mask = (class_ids == cls) & ~static
        if mask.sum() < 3:
            mask = class_ids == cls
        templates[cls] = np.median(windows[mask], axis=0)
        template_std[cls] = templates[cls].std(axis=1)

    r_matrix = np.full((len(windows), 6), np.nan)
    for cls in classes:
        mask = class_ids == cls
        r_matrix[mask] = corr_with_template(windows[mask], templates[cls])

    # Channel weights: a channel only votes when its own motion is comparable
    # to the template motion and the template itself is not flat.
    tstd = np.stack([template_std[cls] for cls in class_ids])
    with np.errstate(divide='ignore', invalid='ignore'):
        weights = np.clip(windows.std(axis=2) / np.maximum(tstd, 1e-9), 0, 1)
    weights = np.nan_to_num(weights, nan=0.0)
    weights[tstd < NOISE_FLOOR[None, :]] = 0.0
    weights[static] = 0.0

    scores, usable = hypothesis_scores(r_matrix, weights)
    best_hyp = np.array([HYPOTHESES[i] for i in np.argmax(
        np.stack([scores[name] for name in HYPOTHESES], axis=1), axis=1)])

    # ---- gravity signature ------------------------------------------------
    gravity = gravity_vectors(windows)
    class_gravity = {}
    for cls in classes:
        mask = (class_ids == cls) & ~static
        if mask.sum() < 3:
            mask = class_ids == cls
        class_gravity[cls] = np.median(gravity[mask], axis=0)

    # ---- per-window strict verdicts ---------------------------------------
    per_window = np.empty(len(windows), dtype=object)
    for i in range(len(windows)):
        if static[i]:
            per_window[i] = 'static'
        elif not usable[i]:
            per_window[i] = 'unusable'
        else:
            per_window[i] = classify_window(r_matrix[i], weights[i])

    strong_neg = ((r_matrix <= R_STRONG) & (weights > 0)).any(axis=1)
    mild_neg = ((r_matrix <= R_SUSPECT) & (weights > 0)).any(axis=1) & ~strong_neg

    # ---- detector 2: class x recording blocks -----------------------------
    blocks = []
    for cls in classes:
        for rec in np.unique(rec_ids[class_ids == cls]):
            mask = (class_ids == cls) & (rec_ids == rec)
            n = int(mask.sum())
            if n < MIN_BLOCK_WINDOWS:
                continue
            block = {
                'cls': int(cls),
                'rec': int(rec),
                'mask': mask,
                'n': n,
                'all_static': bool(static[mask].all()),
                'mean_r': np.nanmean(r_matrix[mask], axis=0),
                'mean_scores': {name: float(np.nanmean(scores[name][mask]))
                                for name in HYPOTHESES},
            }
            block['best'] = max(HYPOTHESES,
                                key=lambda name: block['mean_scores'][name])
            block['margin'] = (block['mean_scores'][block['best']]
                               - block['mean_scores']['normal'])
            votes = best_hyp[mask]
            block['vote'] = float(np.mean(votes == block['best']))

            block_g = gravity[mask].mean(axis=0)
            ref_g = class_gravity[cls]
            flipped_axes = gravity_flip_axes(block_g, ref_g)
            block['block_g'] = block_g
            block['ref_g'] = ref_g
            block['gravity_axes'] = flipped_axes

            template_flip = (block['best'] != 'normal'
                             and block['margin'] >= BLOCK_MARGIN
                             and block['vote'] >= BLOCK_VOTE)
            gravity_ok = gravity_consistent(flipped_axes, block['best'])

            if block['all_static']:
                verdict = 'static'
            elif template_flip and gravity_ok:
                verdict = 'confirmed'
            elif template_flip:
                verdict = 'template_only'
            elif flipped_axes:
                verdict = 'gravity_only'
            else:
                verdict = 'normal'
            block['template_flip'] = template_flip
            block['verdict'] = verdict
            blocks.append(block)

    # ---- detector 3: kNN --------------------------------------------------
    neighbours, _ = pca_knn(windows, class_ids)
    if neighbours.shape[1]:
        neighbour_classes = class_ids[neighbours]
        own_frac = np.mean(neighbour_classes == class_ids[:, None], axis=1)
        majority = np.array([np.bincount(row, minlength=classes.max() + 1).argmax()
                             for row in neighbour_classes])
    else:
        own_frac = np.ones(len(windows))
        majority = class_ids.copy()

    # ---- report -----------------------------------------------------------
    print('\n' + '-' * 78)
    print(' 第一步：类内模板相关（逐组）')
    print('-' * 78)
    print(f'  强判据 (任一路 r<={R_STRONG}) 命中: {int(strong_neg.sum())} 组')
    print(f'  可疑   ({R_STRONG}<r<={R_SUSPECT}): {int(mild_neg.sum())} 组')
    verdict_counts = {}
    for label in per_window:
        verdict_counts[label] = verdict_counts.get(label, 0) + 1
    print('  逐窗判定统计: ' + ', '.join(
        f'{k}={v}' for k, v in sorted(verdict_counts.items())))
    print('  说明: r≈+1 波形正常 / r≈-1 波形镜像(该轴戴反) / r≈0 对不上')
    print('        mirror_all = 六路全负, 旋转无法解释, 属于做错动作/标签错')
    if strong_neg.any():
        print('  命中组按 (类 / 录制段) 分布:')
        for cls in classes:
            for rec in np.unique(rec_ids[class_ids == cls]):
                mask = (class_ids == cls) & (rec_ids == rec) & strong_neg
                if mask.any():
                    print(f'    类{cls:2d} / 录制段{rec:2d}: '
                          f'{int(mask.sum()):3d} 组  '
                          f'组号 {group_ranges(group_ids[mask])}')
        print('  单组计数会漏掉弱信号窗口，下面的会话级统计才是主判据。')

    print('\n' + '-' * 78)
    print(' 第二步：会话级复核（类 × 录制段，模板 + 重力方向）')
    print('-' * 78)
    print('  判定  类 录制段   组数  模板最佳     优势   同意率  '
          '平均r(ax,ay,az / gx,gy,gz)')
    print('  (confirmed=模板与重力都指向同一转轴; template_only=仅模板; '
          'gravity_only=仅重力)')
    for b in sorted(blocks, key=lambda x: (x['rec'], x['cls'])):
        if b['verdict'] == 'normal' or b['verdict'] == 'static':
            continue
        print(f'  {b["verdict"]:<13} 类{b["cls"]:2d} r{b["rec"]:2d} '
              f'{b["n"]:5d}  {HYP_CN[b["best"]]:<10} '
              f'{b["margin"]:+.2f}  {100 * b["vote"]:3.0f}%  '
              f'{fmt_vec(b["mean_r"][:3])} / {fmt_vec(b["mean_r"][3:])}')
        print(f'                 重力 本段={fmt_vec(b["block_g"])} '
              f'同类正常参考={fmt_vec(b["ref_g"])} '
              f'反向轴={sorted(AXIS_CN[a] for a in b["gravity_axes"]) or "无"}')
    print('  注: 重力常只有 1 路明显非零, 此时只能确认"方向反了", '
          '转轴由模板的六路符号决定。')

    # Bundle blocks into sessions, because one mounting error lasts a session.
    print('\n' + '-' * 78)
    print(' 第三步：会话汇总（同一段采集 = 同一次佩戴）')
    print('-' * 78)
    sessions = []
    for rec in np.unique(rec_ids):
        rec_blocks = [b for b in blocks if b['rec'] == rec]
        confirmed = [b for b in rec_blocks if b['verdict'] == 'confirmed']
        template_only = [b for b in rec_blocks if b['verdict'] == 'template_only']
        gravity_only = [b for b in rec_blocks if b['verdict'] == 'gravity_only']
        if not confirmed:
            continue
        axes = {}
        for b in confirmed:
            axes.setdefault(b['best'], []).append(b)
        best_axis, best_blocks = max(axes.items(), key=lambda kv: len(kv[1]))
        mask = rec_ids == rec
        session = {
            'rec': int(rec),
            'hyp': best_axis,
            'confirmed': best_blocks,
            'template_only': template_only,
            'gravity_only': gravity_only,
            'mask': mask,
            'groups': group_ids[mask],
            'classes': sorted(b['cls'] for b in best_blocks),
            'pooled_g': gravity[mask].mean(axis=0),
        }
        sessions.append(session)

    if sessions:
        for s in sessions:
            print(f'  录制段 {s["rec"]}: group_id {group_ranges(s["groups"])} '
                  f'({int(s["mask"].sum())} 组)')
            print(f'    翻转类型: {HYP_CN[s["hyp"]]}')
            print(f'    证据充分的类: {s["classes"]}')
            print(f'    该段池化重力={fmt_vec(s["pooled_g"])} g')
            print('    各类组号:')
            for cls in sorted(set(class_ids[s['mask']])):
                mask = s['mask'] & (class_ids == cls)
                print(f'      类{cls:2d}: {int(mask.sum()):3d} 组  '
                      f'{group_ranges(group_ids[mask])}')
    else:
        print('  没有发现满足"模板 + 重力"双重判据的整段戴反。')

    print('\n' + '-' * 78)
    print(' 第四步：kNN 复核（10 近邻投票，10 类）')
    print('-' * 78)
    for s in sessions:
        mask = s['mask']
        print(f'  录制段 {s["rec"]}: 邻居同类占比 {own_frac[mask].mean():.2f}, '
              f'最近邻多数类=本类的比例 {np.mean(majority[mask] == class_ids[mask]):.0%}')
        foreign = majority[mask] != class_ids[mask]
        if foreign.any():
            counts = np.bincount(class_ids[mask][foreign].astype(int),
                                 minlength=classes.max() + 1)
            top = np.argsort(counts)[::-1][:3]
            print('    多数邻居跑到其他类的窗口所属类: '
                  + ', '.join(f'类{c}({counts[c]})' for c in top if counts[c] > 0))
        print('    ⚠ 整段戴反时，翻转窗口彼此最像、互为邻居，kNN 复核天然"看不出异常"；'
              '因此这里 kNN 只用于排除标签错，不能用来否定戴反。')
    overall_foreign = majority != class_ids
    print(f'  全数据: 最近邻多数类≠自身类的窗口 {int(overall_foreign.sum())} / '
          f'{len(windows)} ({100 * overall_foreign.mean():.1f}%)')

    # ---- conclusion -------------------------------------------------------
    print('\n' + '=' * 78)
    print(' 结论')
    print('=' * 78)
    if sessions:
        for s in sessions:
            all_classes = sorted(set(class_ids[s['mask']]))
            missing = [c for c in all_classes if c not in s['classes']]
            print(f'  ★ 戴反组别: 录制段 {s["rec"]}  '
                  f'(group_id {group_ranges(s["groups"])}, 共 {int(s["mask"].sum())} 组)')
            print(f'  ★ 戴反类别: 类 {", ".join(map(str, all_classes))} 全部')
            print(f'  ★ 翻转类型: {HYP_CN[s["hyp"]]}')
            flipped = ROT_FLIPPED_AXES[s['hyp']]
            unchanged = sorted({0, 1, 2} - set(flipped))[0]
            print(f'     即 {"、".join(AXIS_CN[a] for a in flipped)} 两路 acc 与 gyro '
                  f'反向，{AXIS_CN[unchanged]} 不变')
            if missing:
                print(f'     注: 类 {", ".join(map(str, missing))} 的动态信号没能单独证实'
                      f'（动作不在受影响的轴上，或该类本身信噪比低），'
                      f'但它们与其余类同一段采集、同一次佩戴，按整段处理。')
            print('     影响: 上下滑 / 左右滑 / 顺逆时针中，落在被翻转两轴上的方向会互换。')
            print(f'     修复: 只对这 {int(s["mask"].sum())} 组把 acc 与 gyro 的两个反向轴'
                  f'（{"、".join(AXIS_CN[a] for a in flipped)}）取负即可；'
                  f'Angle 列是设备内部解算量，不能简单取负。')
    else:
        print('  未发现整段戴反。')

    # Blocks that are suspicious but did not clear the two-detector bar.
    session_recs = {s['rec'] for s in sessions}
    weak = [b for b in blocks
            if b['verdict'] in ('template_only', 'gravity_only')
            and b['rec'] not in session_recs]
    if weak:
        print('\n  另外这些块证据不完整（不判为戴反，但建议人工看一眼）:')
        for b in weak:
            print(f'    类{b["cls"]} / 录制段{b["rec"]}（{b["n"]} 组）: '
                  f'{b["verdict"]}, 模板最佳={HYP_CN[b["best"]]}, '
                  f'优势={b["margin"]:+.2f}, 同意率={100 * b["vote"]:.0f}%, '
                  f'重力反向轴={sorted(AXIS_CN[a] for a in b["gravity_axes"]) or "无"}')
    print('\n注: 模板法假设"多数窗口是正常的"；若某一整类在所有录制段都戴反了，')
    print('    模板本身也会翻转，本脚本无法发现（这是该方法原理上的盲区）。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
