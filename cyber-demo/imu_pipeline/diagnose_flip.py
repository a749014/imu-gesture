#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Diagnose and *classify* a reversed IMU mounting from the six raw channels.

The script never changes the input file and writes no CSV / PNG.  It answers:

* which *groups* (blank-line separated gesture executions) were recorded with a
  reversed sensor,
* which *gesture classes* (``MovementId``) are affected,
* how the sensor was rotated (which body axis), and
* **why** the mirror appeared: a real wearing error, or the action itself was
  performed mirrored / the label is wrong.

Two causes can look identical in the dynamic waveform, so the decision needs a
second, independent observable:

``wear_flip``
    The device was mounted rotated by 180 degrees.  A 180-degree rotation is a
    *proper* rotation, so it transforms the dynamic signal **and** the static
    gravity vector with the same matrix.  Diagnosis requires: the six-channel
    correlation signs match a rotation **and** the measured gravity direction
    is the class reference gravity rotated by that same matrix.

``action_mirror``
    The waveform is mirrored but the gravity direction equals the class
    reference.  The sensor was mounted normally, so the person performed the
    opposite action or the label is wrong.  Flipping the axes would be the
    wrong fix here.

``wear_flip_weak``
    Only the gravity direction is rotated; the dynamic evidence is not strong
    enough.  Suspicious, needs a manual look.

``uncertain``
    The dynamic signal looks mirrored but the gravity test cannot confirm or
    reject a rotation.

Three detectors feed the decision:

1. **Class template correlation (main).**
   Every group is resampled onto a fixed 400-point grid, a per-class median
   template is built, and every window is correlated (Pearson r) with its own
   class template on each channel.  r ~ +1 = normal shape, r ~ -1 = mirrored,
   r ~ 0 = does not match.  The sign pattern selects the rotation:

   ``normal``   ( +, +, +, +, +, + )
   ``flip_x``   ( +, -, -, +, -, - )   上下颠倒
   ``flip_y``   ( -, +, -, -, +, - )   左右装反
   ``flip_z``   ( -, -, +, -, -, + )   水平转半圈（前后装反）

2. **Gravity / attitude test (separates wearing from action error).**
   The median raw accelerometer of a window is dominated by gravity.  Pearson r
   removes the mean and therefore ignores it, so this is genuinely independent.
   The block gravity is compared with the class reference gravity after applying
   each rotation; the best matching rotation is the *mounting* explanation.

3. **kNN neighbour vote (cross-check).**
   Windows are z-scored per channel, projected on 50 PCA dimensions and joined
   with their 10 nearest neighbours.  A window whose neighbours mostly belong to
   another class is either label noise or a mirrored action.  Note: a large
   flipped block is internally consistent, so its own windows stay each other's
   neighbours -- the report says so instead of pretending the check passed.

Library usage (import from another script)
------------------------------------------
    from diagnose_flip import FlipDiagnoser

    detector = FlipDiagnoser('merged_imu.csv')
    status = detector.diagnose()          # e.g. 'wear_flip_z'
    detail = detector.analyse()           # full structured result
    groups = detail['wear_flip_groups']   # {class_id: [group_id, ...]}
    detector.print_report()               # human readable report
    detector.interactive_cleanup()        # optional: delete bad groups

Command line
------------
    python diagnose_flip.py                 # uses INPUT_CSV below
    python diagnose_flip.py other.csv       # override the input path
    python diagnose_flip.py --no-ask        # report only, never prompt

After the report the script offers to drop the flagged groups: it accepts an
inclusive range list such as ``952-968,979-1018`` and then asks whether to
overwrite the original CSV or write a new file.
"""
from __future__ import annotations

import os
import re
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
BLOCK_MARGIN = 0.07               # best flip score must beat "normal" by this
BLOCK_VOTE = 0.50                 # and this share of windows must agree

GRAVITY_MIN_G = 0.25              # |g| below this carries no orientation info
GRAVITY_MATCH = 0.75              # cosine needed to trust the attitude match
GRAVITY_CONTRAST = 0.20           # winner must beat the runner-up by this

KNN_K = 10                        # neighbours per window
PCA_DIMS = 50
PCA_FIT_MAX = 4000                # cap on windows used to fit the PCA
RANDOM_SEED = 0

HYPOTHESES = ('normal', 'flip_x', 'flip_y', 'flip_z')
# Expected correlation sign of each channel under every hypothesis.  These are
# proper 180-degree rotations, so they also serve as the gravity rotation.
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
# Same rotations restricted to the three accelerometer axes: used to predict
# what the gravity vector should look like after a mounting rotation.
GRAVITY_SIGNS = {
    'normal': np.array([1, 1, 1], dtype=float),
    'flip_x': np.array([1, -1, -1], dtype=float),
    'flip_y': np.array([-1, 1, -1], dtype=float),
    'flip_z': np.array([-1, -1, 1], dtype=float),
}

# --- Interactive cleanup (offered after the report) -------------------------
# Set ASK_CLEANUP = False (or pass --no-ask) to keep the script read-only.
ASK_CLEANUP = True
# Which block / session causes are offered for deletion.  'uncertain' blocks
# are never auto-selected: the evidence is too weak to drop data silently.
CLEANUP_CAUSES = ('wear_flip', 'action_mirror')
# Suffix appended to the input name for the default "save as new file" target.
DEFAULT_OUTPUT_SUFFIX = '_minus_problem'

# Cause of a block / session.
CAUSE_CN = {
    'normal': '正常',
    'wear_flip': '佩戴戴反',
    'action_mirror': '动作做反/标签错(非佩戴)',
    'uncertain': '证据不足',
    'static': '静态类',
}
# Final verdict returned by FlipDiagnoser.diagnose().
STATUS_CN = {
    'normal': '未发现戴反',
    'wear_flip_x': '佩戴戴反：绕 x 轴翻转 180°（上下颠倒）',
    'wear_flip_y': '佩戴戴反：绕 y 轴翻转 180°（左右装反）',
    'wear_flip_z': '佩戴戴反：绕 z 轴翻转 180°（前后/顺时针转半圈装反）',
    'action_mirror': '动作做反或标签错（不是佩戴问题，不要翻轴）',
    'mixed': '同时存在佩戴戴反与动作做反，需要逐段处理',
    'uncertain': '证据不足，需要人工确认',
}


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
        (scores, usable): ``scores`` maps each hypothesis to an (n,) array;
        ``usable`` is an (n,) mask telling whether the window carried enough
        signal to be scored at all.

    Example:
        scores, usable = hypothesis_scores(r, weights)
        scores['flip_z'].mean()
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
# Detector 2: gravity / attitude signature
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


def gravity_rotation_cosines(block_g, ref_g, min_g=GRAVITY_MIN_G):
    """Cosine similarity of the measured gravity with each rotated reference.

    A 180-degree rotation about a body axis sends ``g_ref`` to
    ``signs * g_ref``, so the hypothesis whose predicted gravity points closest
    to the measured gravity explains the *static* attitude.  This is the test
    that separates "the sensor was mounted rotated" (wear error) from "the same
    sensor, wrong action" (gravity unchanged).

    Parameters:
        block_g: (3,) mean gravity of the block.
        ref_g: (3,) reference gravity (class consensus from other recordings).
        min_g: minimum |g| in g for the test to be meaningful.

    Returns:
        dict hypothesis -> cosine in [-1, 1], or None when either vector is
        too small to carry orientation information.

    Example:
        gravity_rotation_cosines([0.0, -0.8, 0.5], [0.1, 0.5, 0.8])
        # {'normal': -0.27, 'flip_x': 0.27, 'flip_y': -0.85, 'flip_z': 0.85}
    """
    block_g = np.asarray(block_g, dtype=float)
    ref_g = np.asarray(ref_g, dtype=float)
    ref_norm = float(np.linalg.norm(ref_g))
    block_norm = float(np.linalg.norm(block_g))
    if ref_norm < min_g or block_norm < min_g:
        return None
    b = block_g / block_norm
    r = ref_g / ref_norm
    return {name: float(np.dot(b, GRAVITY_SIGNS[name] * r))
            for name in HYPOTHESES}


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
        labels: (n,) integer class labels (kept for signature symmetry).
        k: number of neighbours.
        dims: number of PCA components to keep.
        fit_max: number of windows used to fit the PCA basis.
        seed: random seed for the PCA fitting subsample.

    Returns:
        (neighbours, projection): ``neighbours`` has shape (n, k) and holds
        neighbour indices; ``projection`` has shape (n, k_dims).

    Example:
        nn, proj = pca_knn(windows, labels)
        own = (labels[nn] == labels[:, None]).mean(axis=1)   # 0..1
    """
    n = len(windows)
    if n == 0:
        return np.zeros((0, min(k, max(n - 1, 0))), dtype=int), np.zeros((0, dims))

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
    if len(keep) == 0 or n < 2:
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
# Small formatting helpers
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


# ---------------------------------------------------------------------------
# Deleting groups from the raw CSV
# ---------------------------------------------------------------------------
def parse_group_selection(text, valid=None):
    """Parse a group selection such as ``'952-968, 979-1018'``.

    Ranges are inclusive and may be written in either direction (``968-952``
    is the same as ``952-968``).  Commas, Chinese commas, semicolons, spaces
    and newlines all separate entries, so pasted report text works too.

    Parameters:
        text: raw user input.
        valid: optional iterable of ids that exist in the file.  When given,
            every id outside it is reported through the second return value
            instead of being dropped silently.

    Returns:
        (ids, ignored): sorted numpy array of selected ids and a sorted list of
        ids / tokens that were unparsable or unknown.  ``ids`` is empty when
        nothing could be parsed.

    Example:
        parse_group_selection('952-954, 1000')
        # (array([ 952,  953,  954, 1000]), [])
        parse_group_selection('5,7-6')      # (array([5, 6, 7]), [])
    """
    tokens = [t for t in re.split(r'[,，;；\s]+', str(text).strip()) if t]
    chosen, ignored = set(), []

    for token in tokens:
        range_match = re.fullmatch(r'(\d+)\s*[-~—]\s*(\d+)', token)
        if range_match:
            lo, hi = int(range_match.group(1)), int(range_match.group(2))
            if lo > hi:
                lo, hi = hi, lo
            chosen.update(range(lo, hi + 1))
            continue
        if re.fullmatch(r'\d+', token):
            chosen.add(int(token))
            continue
        ignored.append(token)

    if valid is not None:
        allowed = {int(v) for v in valid}
        missing = sorted(chosen - allowed)
        chosen &= allowed
        ignored.extend(str(v) for v in missing)

    return np.array(sorted(chosen), dtype=int), ignored


def default_output_path(src_path, suffix=DEFAULT_OUTPUT_SUFFIX):
    """Build the default name for a filtered copy next to the input file.

    Parameters:
        src_path: original CSV path.
        suffix: text inserted before the extension.

    Returns:
        Path string such as ``'merged_imu_minus_problem.csv'``.

    Example:
        default_output_path('merged_imu.csv')
        # 'merged_imu_minus_problem.csv'
    """
    root, ext = os.path.splitext(str(src_path))
    return f'{root}{suffix}{ext or ".csv"}'


def write_groups_without(src_path, dst_path, drop_ids):
    """Copy a group-separated IMU CSV while skipping the selected groups.

    The file is streamed line by line and every kept row is copied verbatim, so
    values, quoting, column order and the blank separator lines are preserved
    exactly (unlike a pandas round-trip, which would re-format the floats).
    ``dst_path`` is written through a temporary file and then moved into place,
    so passing the source path as ``dst_path`` is a safe in-place edit.

    Parameters:
        src_path: CSV to read.
        dst_path: CSV to write; may equal ``src_path`` to overwrite.
        drop_ids: iterable of 1-based group ids (blank-line group index, i.e.
            the same numbering as ``group_id`` in :mod:`imu_common`).

    Returns:
        (kept, dropped): number of groups written and number of groups removed.

    Example:
        write_groups_without('merged_imu.csv', 'out.csv', range(952, 969))
        # (1043, 17)
    """
    drop = {int(g) for g in np.asarray(list(drop_ids), dtype=int).ravel()}
    with open(src_path, 'r', encoding='utf-8-sig', newline='') as handle:
        lines = handle.read().splitlines()

    header = lines[0] if lines else ''
    blocks, current = [], []
    for line in lines[1:]:
        if not line.strip():
            if current:
                blocks.append(current)
                current = []
            continue
        current.append(line)
    if current:
        blocks.append(current)

    kept_blocks = [b for i, b in enumerate(blocks, start=1) if i not in drop]
    dropped = len(blocks) - len(kept_blocks)

    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(dst_dir, exist_ok=True)
    tmp_path = f'{dst_path}.tmp'
    with open(tmp_path, 'w', encoding='utf-8', newline='\n') as out:
        if header:
            out.write(header + '\n')
        for block in kept_blocks:
            out.write('\n'.join(block) + '\n\n')
    os.replace(tmp_path, dst_path)
    return len(kept_blocks), dropped


def _safe_input(prompt):
    """Read one line from stdin, turning EOF / Ctrl-C into an empty answer.

    Parameters:
        prompt: text shown before the cursor.

    Returns:
        The typed line, or ``''`` when stdin was closed or the user aborted.
        Callers treat ``''`` as "no", so an interrupted prompt never deletes
        data.

    Example:
        name = _safe_input('文件名: ')
    """
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        print('')
        return ''


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class FlipDiagnoser:
    """Detect and classify a reversed IMU mounting.

    The class owns the whole pipeline so other scripts can reuse it without
    parsing console text::

        detector = FlipDiagnoser('merged_imu.csv')
        status = detector.diagnose()        # 'wear_flip_z' / 'action_mirror' / ...
        detail = detector.analyse()         # structured result dictionary
        detector.print_report()             # human readable report

    Attributes (available after :meth:`analyse`):
        windows: (n, 6, N_GRID) resampled windows.
        meta: dict of aligned per-window arrays.
        blocks: per (class x recording) diagnosis list.
        sessions: per recording summary list.
        result: JSON-friendly result dictionary.
    """

    def __init__(self, csv_path=INPUT_CSV, n_grid=N_GRID,
                 min_group_rows=MIN_GROUP_ROWS):
        """Store the configuration; no file is read yet.

        Parameters:
            csv_path: raw CSV to diagnose.
            n_grid: resampling length of every gesture group.
            min_group_rows: groups shorter than this are skipped.

        Example:
            detector = FlipDiagnoser('merged_imu.csv')
        """
        self.csv_path = str(csv_path)
        self.n_grid = int(n_grid)
        self.min_group_rows = int(min_group_rows)
        self.windows = None
        self.meta = None
        self.skipped = []
        self.blocks = []
        self.sessions = []
        self.result = None

    # -- public API ---------------------------------------------------------
    def load(self):
        """Read the CSV, split it by blank lines and build the windows.

        Returns:
            self, so calls can be chained.

        Example:
            detector = FlipDiagnoser('merged_imu.csv').load()
        """
        groups = imu_common.read_raw_groups(self.csv_path)
        frame = imu_common._groups_to_frame(groups, self.csv_path)
        self.windows, self.meta, self.skipped = build_windows(
            frame, self.n_grid, self.min_group_rows)
        return self

    def analyse(self):
        """Run every detector and build the structured result.

        Returns:
            The result dictionary (also stored on ``self.result``).  Its keys
            are ``status``, ``status_text``, ``sessions``, ``blocks``,
            ``suspect_blocks``, ``wear_flip_groups`` and ``summary``.

        Example:
            result = FlipDiagnoser('merged_imu.csv').analyse()
            result['wear_flip_groups']      # {1: [952, ...], ...}
        """
        if self.windows is None:
            self.load()
        if len(self.windows) == 0:
            self.result = {'status': 'normal', 'status_text': STATUS_CN['normal'],
                           'sessions': [], 'blocks': [], 'suspect_blocks': [],
                           'wear_flip_groups': {}, 'summary': {}}
            return self.result

        self._prepare()
        self.blocks = self._diagnose_blocks()
        self.sessions = self._build_sessions()
        status = self._decide_status()

        wear_groups = {}
        for session in self.sessions:
            if session['cause'] != 'wear_flip':
                continue
            # The mounting error lasts the whole session, so every class of the
            # session belongs to the fix list.  Which classes were confirmed on
            # their own is kept in the session record.
            for cls in sorted(set(int(c) for c in self.class_ids[session['mask']])):
                mask = session['mask'] & (self.class_ids == cls)
                wear_groups.setdefault(int(cls), sorted(
                    int(g) for g in self.group_ids[mask]))

        self.result = {
            'status': status,
            'status_text': STATUS_CN[status],
            'sessions': [self._session_dict(s) for s in self.sessions],
            'blocks': [self._block_dict(b) for b in self.blocks],
            'suspect_blocks': [self._block_dict(b) for b in self.blocks
                               if b['cause'] in ('action_mirror', 'uncertain')
                               and not any(s['rec'] == b['rec']
                                           and s['cause'] == 'wear_flip'
                                           for s in self.sessions)],
            'wear_flip_groups': wear_groups,
            'summary': {
                'n_groups': int(len(self.windows)),
                'n_skipped': int(len(self.skipped)),
                'classes': [int(c) for c in self.classes],
                'recordings': [int(r) for r in np.unique(self.rec_ids)],
            },
        }
        return self.result

    def diagnose(self):
        """Return the final wearing-error type as a short string.

        Returns:
            One of ``'normal'``, ``'wear_flip_x'``, ``'wear_flip_y'``,
            ``'wear_flip_z'``, ``'action_mirror'``, ``'mixed'`` or
            ``'uncertain'``.

        Example:
            FlipDiagnoser('merged_imu.csv').diagnose()     # 'wear_flip_z'
        """
        return self.analyse()['status']

    def affected_groups(self):
        """Return the group ids that should be axis-flipped, grouped by class.

        Every group of a flipped session is included, because one mounting error
        lasts a whole recording.  Which classes were confirmed on their own is
        available in ``analyse()['sessions'][i]['confirmed_classes']``.

        Returns:
            dict class_id -> sorted list of group ids.  Empty when the verdict
            is not a wearing error.

        Example:
            FlipDiagnoser('merged_imu.csv').affected_groups()
            # {1: [952, 953, ...], 2: [...]}
        """
        return self.analyse()['wear_flip_groups']

    def print_report(self):
        """Print the human readable report to stdout.

        Returns:
            None.

        Example:
            FlipDiagnoser('merged_imu.csv').print_report()
        """
        print(self.report())

    # -- cleanup ------------------------------------------------------------
    def problem_groups(self, causes=CLEANUP_CAUSES):
        """Return the group ids the report flagged, grouped by cause.

        A wearing error lasts a whole recording, so every group of a flipped
        session is included even when only some classes confirmed the flip on
        their own.

        Parameters:
            causes: block / session causes to collect.  Defaults to
                ``CLEANUP_CAUSES`` (``wear_flip`` + ``action_mirror``).

        Returns:
            dict cause -> sorted list of group ids.  Empty when nothing was
            flagged.

        Example:
            FlipDiagnoser('merged_imu.csv').problem_groups()
            # {'wear_flip': [952, 953, ...], 'action_mirror': [1234, ...]}
        """
        if self.result is None:
            self.analyse()
        found = {}
        for session in self.sessions:
            if session['cause'] in causes:
                found.setdefault(session['cause'], set()).update(
                    int(g) for g in session['groups'])
        for block in self.blocks:
            if block['cause'] in causes:
                found.setdefault(block['cause'], set()).update(
                    int(g) for g in block['group_ids'])
        return {cause: sorted(ids) for cause, ids in found.items()}

    def interactive_cleanup(self, default_output=None):
        """Ask what to delete after the report and write the filtered CSV.

        Two questions are asked on stdin:

        1. which groups to drop -- press Enter for the groups the report just
           flagged, type a selection such as ``952-968,979-1018`` to choose
           manually, or ``n`` to skip;
        2. overwrite the input file, or save a copy under a new name.

        Nothing is written when the answer is cancelled, the verdict is
        ``normal`` or stdin is not a terminal, so the script stays safe in
        pipelines (use --no-ask there).

        Parameters:
            default_output: default path offered for "save as new file".
                Defaults to ``<input>_minus_problem.csv``.

        Returns:
            dict with ``dropped``, ``kept`` and ``output`` keys, or None when
            nothing was written.

        Example:
            FlipDiagnoser('merged_imu.csv').interactive_cleanup()
            # {'dropped': 287, 'kept': 1043, 'output': 'merged_imu_clean.csv'}
        """
        result = self.result if self.result is not None else self.analyse()
        total = len(self.windows) + len(self.skipped)
        if result['status'] == 'normal':
            print('结论为“未发现戴反”，没有需要删除的组。')
            return None

        flagged = self.problem_groups()
        auto = sorted({g for ids in flagged.values() for g in ids})
        if not auto:
            print('没有可自动判定的问题组；如需手工删除，请直接给出组号范围。')
            auto = []

        if auto:
            detail = '，'.join(f'{CAUSE_CN[c]} {len(ids)} 组'
                              for c, ids in sorted(flagged.items()))
            print('')
            print(f'检测到 {len(auto)} 个问题组（{detail}），'
                  f'文件共 {total} 组。')
            print('  回车 = 删除上面这些组')
        print('  输入组号范围(含边界，如 952-968,979-1018) = 只删除这些组')
        print('  n = 不处理')

        answer = _safe_input('选择: ').strip()
        if answer == '':
            drop = auto
        elif answer.lower() in ('n', 'no', 'q', 'quit', '取消', '否'):
            print('未做任何修改。')
            return None
        else:
            valid = None if not self.meta else (
                set(int(g) for g in self.group_ids) | set(self.skipped))
            drop, ignored = parse_group_selection(answer, valid)
            if ignored:
                print(f'  忽略无法识别或文件中不存在的项: {", ".join(ignored)}')
            if len(drop) == 0:
                print('没有解析出有效组号，未做任何修改。')
                return None

        drop_list = [int(g) for g in drop]
        print(f'准备删除 {len(drop_list)} 组: '
              f'{group_ranges(drop_list)}（保留 {total - len(drop_list)} 组）')
        if total - len(drop_list) <= 0:
            print('  警告: 这会删除文件里的全部组。')

        new_path = default_output or default_output_path(self.csv_path)
        print('输出方式:')
        print(f'  1 = 覆盖原文件 {self.csv_path}')
        print(f'  2 = 保存为新文件（默认 {new_path}）')
        print('  其他/回车 = 取消')
        choice = _safe_input('选择 [1/2]: ').strip().lower()

        if choice == '1':
            dst = self.csv_path
        elif choice == '2':
            typed = _safe_input(f'新文件名 [{os.path.basename(new_path)}]: ').strip()
            dst = os.path.join(os.path.dirname(os.path.abspath(new_path)),
                               typed) if typed else new_path
        else:
            print('已取消，未写入任何文件。')
            return None

        if os.path.exists(dst) and os.path.abspath(dst) != os.path.abspath(
                self.csv_path):
            confirm = _safe_input(f'{dst} 已存在，覆盖？[y/N]: ').strip().lower()
            if confirm not in ('y', 'yes', '是'):
                print('已取消，未写入任何文件。')
                return None

        kept, dropped = write_groups_without(self.csv_path, dst, drop_list)
        print(f'已写入 {dst}: 保留 {kept} 组，删除 {dropped} 组。')
        return {'dropped': int(dropped), 'kept': int(kept), 'output': str(dst)}

    # -- internals ----------------------------------------------------------
    def _prepare(self):
        """Compute the per-window features shared by all detectors."""
        meta = self.meta
        self.class_ids = meta['class_id']
        self.rec_ids = meta['rec_id']
        self.group_ids = meta['group_id']
        self.classes = np.unique(self.class_ids)

        self.gyro_energy, self.acc_energy = window_energies(self.windows)
        self.static = ((self.gyro_energy < STATIC_GYRO_DPS)
                       & (self.acc_energy < STATIC_ACC_G))

        # Per-class median templates (static windows excluded).
        self.templates, self.template_std = {}, {}
        for cls in self.classes:
            mask = (self.class_ids == cls) & ~self.static
            if mask.sum() < 3:
                mask = self.class_ids == cls
            self.templates[cls] = np.median(self.windows[mask], axis=0)
            self.template_std[cls] = self.templates[cls].std(axis=1)

        self.r_matrix = np.full((len(self.windows), 6), np.nan)
        for cls in self.classes:
            mask = self.class_ids == cls
            self.r_matrix[mask] = corr_with_template(self.windows[mask],
                                                     self.templates[cls])

        # A channel only votes when its own motion is comparable to the
        # template motion and the template itself is not flat.
        tstd = np.stack([self.template_std[cls] for cls in self.class_ids])
        with np.errstate(divide='ignore', invalid='ignore'):
            weights = np.clip(self.windows.std(axis=2)
                              / np.maximum(tstd, 1e-9), 0, 1)
        weights = np.nan_to_num(weights, nan=0.0)
        weights[tstd < NOISE_FLOOR[None, :]] = 0.0
        weights[self.static] = 0.0
        self.weights = weights

        self.scores, self.usable = hypothesis_scores(self.r_matrix, weights)
        stacked = np.stack([self.scores[name] for name in HYPOTHESES], axis=1)
        self.best_hyp = np.array([HYPOTHESES[i] for i in np.argmax(stacked, axis=1)])

        self.gravity = gravity_vectors(self.windows)

        # Per-window strict verdict for the report.
        self.per_window = np.empty(len(self.windows), dtype=object)
        for i in range(len(self.windows)):
            if self.static[i]:
                self.per_window[i] = 'static'
            elif not self.usable[i]:
                self.per_window[i] = 'unusable'
            else:
                self.per_window[i] = classify_window(self.r_matrix[i],
                                                     self.weights[i])
        self.strong_neg = ((self.r_matrix <= R_STRONG)
                           & (self.weights > 0)).any(axis=1)
        self.mild_neg = (((self.r_matrix <= R_SUSPECT)
                          & (self.weights > 0)).any(axis=1)) & ~self.strong_neg

    def _class_reference_gravity(self, cls, rec):
        """Class consensus gravity computed without the given recording.

        Leaving the block out keeps a large flipped block from pulling its own
        reference towards itself.

        Parameters:
            cls: class id.
            rec: recording id to exclude.

        Returns:
            (3,) reference gravity, or None when too few windows remain.

        Example:
            ref = self._class_reference_gravity(3, 4)
        """
        mask = (self.class_ids == cls) & (self.rec_ids != rec) & ~self.static
        if mask.sum() < 5:
            mask = (self.class_ids == cls) & ~self.static
        if mask.sum() < 3:
            mask = self.class_ids == cls
        if mask.sum() == 0:
            return None
        return np.median(self.gravity[mask], axis=0)

    def _diagnose_blocks(self):
        """Build one diagnosis record per (class x recording) block.

        Returns:
            List of block dictionaries, each with the template evidence, the
            gravity evidence, the inferred cause and the verdict.

        Example:
            blocks = self._diagnose_blocks()
        """
        blocks = []
        for cls in self.classes:
            for rec in np.unique(self.rec_ids[self.class_ids == cls]):
                mask = (self.class_ids == cls) & (self.rec_ids == rec)
                n = int(mask.sum())
                if n < MIN_BLOCK_WINDOWS:
                    continue

                block = {
                    'cls': int(cls),
                    'rec': int(rec),
                    'mask': mask,
                    'n': n,
                    'group_ids': self.group_ids[mask],
                    'all_static': bool(self.static[mask].all()),
                    'mean_r': np.nanmean(self.r_matrix[mask], axis=0),
                    'mirror_all_frac': float(np.mean(
                        self.per_window[mask] == 'mirror_all')),
                }
                block['mean_scores'] = {
                    name: float(np.nanmean(self.scores[name][mask]))
                    for name in HYPOTHESES}
                block['best'] = max(HYPOTHESES,
                                    key=lambda name: block['mean_scores'][name])
                block['margin'] = (block['mean_scores'][block['best']]
                                   - block['mean_scores']['normal'])
                block['vote'] = float(np.mean(self.best_hyp[mask]
                                              == block['best']))
                block['template_flip'] = (block['best'] != 'normal'
                                          and block['margin'] >= BLOCK_MARGIN
                                          and block['vote'] >= BLOCK_VOTE)

                # Static attitude: which rotation explains the gravity vector?
                block_g = self.gravity[mask].mean(axis=0)
                ref_g = self._class_reference_gravity(cls, rec)
                block['block_g'] = block_g
                block['ref_g'] = ref_g
                if ref_g is None:
                    cos, mount, g_hyp, g_contrast = None, 'unknown', None, 0.0
                    flipped_axes = set()
                else:
                    cos = gravity_rotation_cosines(block_g, ref_g)
                    flipped_axes = gravity_flip_axes(block_g, ref_g)
                    if cos is None:
                        mount, g_hyp, g_contrast = 'unknown', None, 0.0
                    else:
                        ranked = sorted(HYPOTHESES,
                                        key=lambda h: cos[h], reverse=True)
                        g_hyp = ranked[0]
                        g_contrast = cos[ranked[0]] - cos[ranked[1]]
                        if ranked[0] == 'normal' and cos['normal'] >= GRAVITY_MATCH:
                            mount = 'unchanged'
                        elif (ranked[0] != 'normal'
                              and cos[ranked[0]] >= GRAVITY_MATCH
                              and g_contrast >= GRAVITY_CONTRAST):
                            mount = 'flipped'
                        else:
                            mount = 'unclear'
                block['gravity_cos'] = cos
                block['gravity_hyp'] = g_hyp
                block['gravity_contrast'] = g_contrast
                block['gravity_axes'] = flipped_axes
                block['mount'] = mount

                block['cause'], block['verdict'] = self._classify_cause(block)
                blocks.append(block)
        return blocks

    @staticmethod
    def _classify_cause(block):
        """Decide why a block looks mirrored (wear error vs action error).

        A mirror is only called a wearing error when the static gravity vector
        is rotated by the *same* rotation as the dynamic signal.  A mirrored
        dynamic signal with an unchanged attitude means the action itself was
        performed mirrored (or the label is wrong), and flipping the axes would
        be the wrong fix.

        Parameters:
            block: block dictionary filled by :meth:`_diagnose_blocks`.

        Returns:
            (cause, verdict) where verdict is a short tag for the report.

        Example:
            cause, verdict = FlipDiagnoser._classify_cause(block)
            # ('wear_flip', 'confirmed')
        """
        if block['all_static']:
            return 'static', 'static'
        if block['template_flip']:
            if (block['mount'] == 'flipped'
                    and block['gravity_hyp'] == block['best']):
                return 'wear_flip', 'confirmed'
            if block['mount'] == 'unchanged':
                return 'action_mirror', 'mirror'
            return 'uncertain', 'uncertain'
        # All six channels negative is a mirror, which no rotation can produce,
        # but the attitude says the sensor never moved: action / label error.
        if (block['mirror_all_frac'] >= 0.30
                and block['mount'] == 'unchanged'):
            return 'action_mirror', 'mirror'
        return 'normal', 'normal'

    def _build_sessions(self):
        """Aggregate blocks per recording, because one mounting error lasts a
        whole session.

        Returns:
            List of session dictionaries.

        Example:
            sessions = self._build_sessions()
            sessions[0]['cause']          # 'wear_flip'
        """
        sessions = []
        for rec in np.unique(self.rec_ids):
            rec_blocks = [b for b in self.blocks if b['rec'] == rec]
            wear = [b for b in rec_blocks if b['cause'] == 'wear_flip']
            mirror = [b for b in rec_blocks if b['cause'] == 'action_mirror']

            def strong(blocks, min_margin=0.20):
                return len(blocks) >= 2 or (
                    len(blocks) == 1 and blocks[0]['n'] >= 20
                    and blocks[0]['margin'] >= min_margin)

            if strong(wear):
                cause, chosen = 'wear_flip', wear
            elif strong(mirror, min_margin=0.25):
                cause, chosen = 'action_mirror', mirror
            else:
                continue

            axes = {}
            for b in chosen:
                axes.setdefault(b['best'], []).append(b)
            hypothesis, supporting = max(axes.items(),
                                         key=lambda kv: len(kv[1]))
            mask = self.rec_ids == rec
            sessions.append({
                'rec': int(rec),
                'cause': cause,
                'hyp': hypothesis,
                'mask': mask,
                'mask_classes': self.class_ids[mask],
                'groups': self.group_ids[mask],
                'classes': sorted(int(b['cls']) for b in supporting),
                'supporting': supporting,
                'n_supporting': len(supporting),
                'pooled_g': self.gravity[mask].mean(axis=0),
            })
        return sessions

    def _decide_status(self):
        """Collapse the sessions into the single verdict string.

        Returns:
            One of the ``STATUS_CN`` keys.

        Example:
            self._decide_status()         # 'wear_flip_z'
        """
        wear = [s for s in self.sessions if s['cause'] == 'wear_flip']
        mirror = [s for s in self.sessions if s['cause'] == 'action_mirror']
        wear_axes = {s['hyp'] for s in wear}

        if wear and mirror:
            return 'mixed'
        if len(wear_axes) == 1:
            return 'wear_flip_' + wear_axes.pop().split('_')[1]
        if len(wear_axes) > 1:
            return 'mixed'
        if mirror:
            return 'action_mirror'
        if any(b['cause'] == 'uncertain' for b in self.blocks):
            return 'uncertain'
        return 'normal'

    @staticmethod
    def _block_dict(block):
        """Convert a block record into a JSON-friendly dictionary.

        Parameters:
            block: internal block dictionary.

        Returns:
            Dictionary of plain Python types.

        Example:
            FlipDiagnoser._block_dict(block)['cause']
        """
        return {
            'class_id': int(block['cls']),
            'recording_id': int(block['rec']),
            'n_groups': int(block['n']),
            'group_ids': [int(g) for g in block['group_ids']],
            'best_hypothesis': block['best'],
            'margin': round(float(block['margin']), 4),
            'vote': round(float(block['vote']), 4),
            'mean_r': [round(float(v), 4) for v in block['mean_r']],
            'mount': block['mount'],
            'gravity_hypothesis': block['gravity_hyp'],
            'gravity_axes': sorted(AXIS_CN[a] for a in block['gravity_axes']),
            'cause': block['cause'],
            'verdict': block['verdict'],
        }

    @staticmethod
    def _session_dict(session):
        """Convert a session record into a JSON-friendly dictionary.

        Parameters:
            session: internal session dictionary.

        Returns:
            Dictionary of plain Python types.

        Example:
            FlipDiagnoser._session_dict(session)['cause']
        """
        return {
            'recording_id': int(session['rec']),
            'cause': session['cause'],
            'hypothesis': session['hyp'],
            'group_ids': [int(g) for g in session['groups']],
            'group_ranges': group_ranges(session['groups']),
            'classes': [int(c) for c in sorted(set(
                int(c) for c in session['mask_classes']))],
            'confirmed_classes': [int(c) for c in session['classes']],
            'n_groups': int(len(session['groups'])),
            'n_supporting_blocks': int(session['n_supporting']),
            'pooled_gravity': [round(float(v), 4) for v in session['pooled_g']],
        }

    # -- report -------------------------------------------------------------
    def report(self):
        """Build the complete console report.

        Returns:
            The report as one string (no trailing newline).

        Example:
            text = FlipDiagnoser('merged_imu.csv').report()
        """
        self.analyse()
        if not self.result.get('summary'):
            return '没有可用的动作组（所有组都被跳过了）。'
        lines = []
        emit = lines.append

        emit('=' * 78)
        emit(' IMU 戴反诊断（只用原始 6 路信号：AccX/Y/Z + GyroX/Y/Z）')
        emit(f' 输入文件: {self.csv_path}')
        emit('=' * 78)
        emit(f'总组数: {len(self.windows) + len(self.skipped)}   '
             f'有效组: {len(self.windows)}   '
             f'跳过(行数<{self.min_group_rows}): {len(self.skipped)}')
        if self.skipped:
            emit(f'  跳过的组号: {group_ranges(self.skipped)}')
        emit(f'类别: {self.classes.min()}..{self.classes.max()}   '
             f'录制段: {len(np.unique(self.rec_ids))}   '
             f'网格: {self.windows.shape[2]} 点/组')

        emit('')
        emit('每类组数 / 运动强度（判断该类能不能用模板法）:')
        for cls in self.classes:
            mask = self.class_ids == cls
            tag = ''
            if (self.gyro_energy[mask].mean() < STATIC_GYRO_DPS
                    and self.acc_energy[mask].mean() < STATIC_ACC_G):
                tag = '  <- 静态类，无动态波形'
            emit(f'  类{cls:2d}: {int(mask.sum()):4d} 组  '
                 f'|gyro|={self.gyro_energy[mask].mean():6.1f} dps  '
                 f'acc动态={self.acc_energy[mask].mean():.3f} g{tag}')

        self._report_step1(emit)
        self._report_step2(emit)
        self._report_step3(emit)
        self._report_step4(emit)
        self._report_conclusion(emit)
        return '\n'.join(lines)

    def _report_step1(self, emit):
        """Emit the per-window template correlation section."""
        emit('')
        emit('-' * 78)
        emit(' 第一步：类内模板相关（逐组）')
        emit('-' * 78)
        emit(f'  强判据 (任一路 r<={R_STRONG}) 命中: {int(self.strong_neg.sum())} 组')
        emit(f'  可疑   ({R_STRONG}<r<={R_SUSPECT}): {int(self.mild_neg.sum())} 组')
        counts = {}
        for label in self.per_window:
            counts[label] = counts.get(label, 0) + 1
        emit('  逐窗判定统计: ' + ', '.join(f'{k}={v}'
                                            for k, v in sorted(counts.items())))
        emit('  说明: r≈+1 波形正常 / r≈-1 波形镜像(该轴戴反) / r≈0 对不上')
        emit('        mirror_all = 六路全负, 旋转无法解释, 属于做错动作/标签错')
        if self.strong_neg.any():
            emit('  命中组按 (类 / 录制段) 分布:')
            for cls in self.classes:
                for rec in np.unique(self.rec_ids[self.class_ids == cls]):
                    mask = ((self.class_ids == cls) & (self.rec_ids == rec)
                            & self.strong_neg)
                    if mask.any():
                        emit(f'    类{cls:2d} / 录制段{rec:2d}: '
                             f'{int(mask.sum()):3d} 组  '
                             f'组号 {group_ranges(self.group_ids[mask])}')
            emit('  单组计数会漏掉弱信号窗口，下面的会话级统计才是主判据。')

    def _report_step2(self, emit):
        """Emit the per-block template + gravity table."""
        emit('')
        emit('-' * 78)
        emit(' 第二步：分块复核（类 × 录制段，模板 + 重力姿态）')
        emit('-' * 78)
        emit('  原因判定:')
        emit('    wear_flip      动态镜像 + 重力同为该旋转   -> 佩戴戴反')
        emit('    action_mirror  动态镜像 + 重力与同类正常一致 -> 动作做反/标签错')
        emit('    uncertain      模板说镜像, 重力无法确认(三轴姿态差异太大)')
        emit('    static         静态类, 无动态波形, 不做模板判定')
        emit('')
        emit('  原因            类 录制段  组数  模板最佳     优势  同意率  '
             '重力cos(最佳/次佳)  平均r(ax,ay,az / gx,gy,gz)')
        for b in sorted(self.blocks, key=lambda x: (x['rec'], x['cls'])):
            if b['cause'] in ('normal', 'static'):
                continue
            if b['gravity_cos'] is None:
                cos_text = '   n/a  '
            else:
                cos_text = f'{b["gravity_cos"][b["gravity_hyp"]]:.2f}/' \
                           f'{b["gravity_cos"][b["gravity_hyp"]] - b["gravity_contrast"]:.2f}'
            emit(f'  {b["cause"]:<15} 类{b["cls"]:2d} r{b["rec"]:2d} '
                 f'{b["n"]:4d}  {HYP_CN[b["best"]]:<10} '
                 f'{b["margin"]:+.2f}  {100 * b["vote"]:3.0f}%  {cos_text}  '
                 f'{fmt_vec(b["mean_r"][:3])} / {fmt_vec(b["mean_r"][3:])}')
            emit(f'                 重力 本段={fmt_vec(b["block_g"])} '
                 f'同类正常参考={fmt_vec(b["ref_g"]) if b["ref_g"] is not None else "n/a"} '
                 f'反向轴={sorted(AXIS_CN[a] for a in b["gravity_axes"]) or "无"}')

    def _report_step3(self, emit):
        """Emit the per-session summary."""
        emit('')
        emit('-' * 78)
        emit(' 第三步：会话汇总（同一段采集 = 同一次佩戴）')
        emit('-' * 78)
        if not self.sessions:
            emit('  没有发现整段异常。')
            return
        for s in self.sessions:
            emit(f'  录制段 {s["rec"]}: {CAUSE_CN[s["cause"]]} / '
                 f'{HYP_CN[s["hyp"]]}')
            emit(f'    group_id {group_ranges(s["groups"])} '
                 f'（{int(s["mask"].sum())} 组, 支持块 {s["n_supporting"]} 个）')
            emit(f'    证据充分的类: {s["classes"]}')
            emit(f'    该段池化重力={fmt_vec(s["pooled_g"])} g')
            emit('    各类组号:')
            for cls in sorted(set(self.class_ids[s['mask']])):
                mask = s['mask'] & (self.class_ids == cls)
                emit(f'      类{cls:2d}: {int(mask.sum()):3d} 组  '
                     f'{group_ranges(self.group_ids[mask])}')

    def _report_step4(self, emit):
        """Emit the kNN cross-check section."""
        emit('')
        emit('-' * 78)
        emit(' 第四步：kNN 复核（10 近邻投票）')
        emit('-' * 78)
        neighbours, _ = pca_knn(self.windows, self.class_ids)
        if neighbours.shape[1]:
            neighbour_classes = self.class_ids[neighbours]
            own_frac = np.mean(neighbour_classes == self.class_ids[:, None],
                               axis=1)
            majority = np.array([np.bincount(row, minlength=self.classes.max() + 1).argmax()
                                 for row in neighbour_classes])
        else:
            own_frac = np.ones(len(self.windows))
            majority = self.class_ids.copy()

        for s in self.sessions:
            mask = s['mask']
            emit(f'  录制段 {s["rec"]}: 邻居同类占比 {own_frac[mask].mean():.2f}, '
                 f'最近邻多数类=本类的比例 '
                 f'{np.mean(majority[mask] == self.class_ids[mask]):.0%}')
            foreign = majority[mask] != self.class_ids[mask]
            if foreign.any():
                counts = np.bincount(self.class_ids[mask][foreign].astype(int),
                                     minlength=self.classes.max() + 1)
                top = np.argsort(counts)[::-1][:3]
                emit('    多数邻居跑到其他类的窗口所属类: '
                     + ', '.join(f'类{c}({counts[c]})'
                                 for c in top if counts[c] > 0))
            emit('    ⚠ 整段戴反时，翻转窗口彼此最像、互为邻居，kNN 复核天然'
                 '"看不出异常"；因此这里 kNN 只用于排除标签错，不能用来否定戴反。')
        emit(f'  全数据: 最近邻多数类≠自身类的窗口 '
             f'{int((majority != self.class_ids).sum())} / {len(self.windows)} '
             f'({100 * np.mean(majority != self.class_ids):.1f}%)')

    def _report_conclusion(self, emit):
        """Emit the final verdict and the list of suspicious blocks."""
        emit('')
        emit('=' * 78)
        emit(' 结论')
        emit('=' * 78)
        emit(f'  诊断类型: {self.result["status"]}  '
             f'->  {self.result["status_text"]}')

        for s in self.sessions:
            if s['cause'] != 'wear_flip':
                continue
            all_classes = sorted(set(int(c) for c in self.class_ids[s['mask']]))
            missing = [c for c in all_classes if c not in s['classes']]
            emit(f'  ★ 戴反组别: 录制段 {s["rec"]}  '
                 f'(group_id {group_ranges(s["groups"])}, '
                 f'共 {int(s["mask"].sum())} 组)')
            emit(f'  ★ 戴反类别: 类 {", ".join(map(str, all_classes))} 全部')
            emit(f'  ★ 翻转类型: {HYP_CN[s["hyp"]]}')
            flipped = ROT_FLIPPED_AXES[s['hyp']]
            unchanged = sorted({0, 1, 2} - set(flipped))[0]
            emit(f'     即 {"、".join(AXIS_CN[a] for a in flipped)} 两路 acc 与 gyro '
                 f'反向，{AXIS_CN[unchanged]} 不变')
            if missing:
                emit(f'     注: 类 {", ".join(map(str, missing))} 的动态信号没能单独证实'
                     f'（动作不在受影响的轴上，或该类本身信噪比低），'
                     f'但它们与其余类同一段采集、同一次佩戴，按整段处理。')
            emit('     影响: 上下滑 / 左右滑 / 顺逆时针中，落在被翻转两轴上的方向会互换。')
            emit(f'     修复: 只对这 {int(s["mask"].sum())} 组把 acc 与 gyro 的两个反向轴'
                 f'（{"、".join(AXIS_CN[a] for a in flipped)}）取负即可；'
                 f'Angle 列是设备内部解算量，不能简单取负。')

        mirror_blocks = [b for b in self.blocks if b['cause'] == 'action_mirror']
        if mirror_blocks:
            emit('')
            emit('  动作做反 / 标签错（动态镜像但重力姿态正常，翻轴也没用）:')
            for b in mirror_blocks:
                emit(f'    类{b["cls"]} / 录制段{b["rec"]}（{b["n"]} 组, '
                     f'组号 {group_ranges(b["group_ids"])}）: '
                     f'模板最佳={HYP_CN[b["best"]]}, 优势={b["margin"]:+.2f}, '
                     f'重力最佳={HYP_CN[b["gravity_hyp"]] if b["gravity_hyp"] else "n/a"}, '
                     f'重力反向轴={sorted(AXIS_CN[a] for a in b["gravity_axes"]) or "无"}')
            emit('    判据: 若真是佩戴戴反，重力方向必须同样被旋转；'
                 '这里重力与同类正常一致，所以是动作/标签问题。')

        session_recs = {s['rec'] for s in self.sessions}
        weak = [b for b in self.blocks
                if b['cause'] == 'uncertain'
                and b['rec'] not in session_recs]
        if weak:
            emit('')
            emit('  证据不完整（不判为戴反，但建议人工看一眼）:')
            for b in weak:
                emit(f'    类{b["cls"]} / 录制段{b["rec"]}（{b["n"]} 组）: '
                     f'{CAUSE_CN[b["cause"]]}, 模板最佳={HYP_CN[b["best"]]}, '
                     f'优势={b["margin"]:+.2f}, 同意率={100 * b["vote"]:.0f}%, '
                     f'重力反向轴={sorted(AXIS_CN[a] for a in b["gravity_axes"]) or "无"}')

        emit('')
        emit('注: 模板法假设"多数窗口是正常的"；若某一整类在所有录制段都戴反了，')
        emit('    模板本身也会翻转，本脚本无法发现（这是该方法原理上的盲区）。')

        flagged = self.problem_groups()
        if flagged:
            total = sum(len(ids) for ids in flagged.values())
            emit('')
            emit(f'  检出问题组共 {total} 组。退出报告后可选择删除：')
            emit('    回车 = 删除以上全部问题组 / 输入 952-968,979-1018 = 只删这些组'
                 ' / n = 不处理；随后再选覆盖原文件或另存为新文件。')


def diagnose_file(csv_path=INPUT_CSV, **kwargs):
    """One-line helper for other scripts: return the wearing-error type.

    Parameters:
        csv_path: raw CSV to diagnose.
        **kwargs: forwarded to :class:`FlipDiagnoser`.

    Returns:
        The verdict string, e.g. ``'wear_flip_z'``.

    Example:
        from diagnose_flip import diagnose_file
        diagnose_file('merged_imu.csv')       # 'wear_flip_z'
    """
    return FlipDiagnoser(csv_path, **kwargs).diagnose()


def main(argv=None):
    """Run the diagnosis from the command line, then offer to delete groups.

    Parameters:
        argv: optional argument list.  The first non-flag item may be an input
            CSV path overriding ``INPUT_CSV``; ``--no-ask`` / ``-n`` disables
            the deletion prompt and keeps the run read-only.

    Returns:
        Process exit code (0 on success).

    Example:
        main(['merged_imu.csv'])
        main(['merged_imu.csv', '--no-ask'])
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    ask = ASK_CLEANUP
    args = []
    for item in argv:
        if item in ('--no-ask', '-n'):
            ask = False
        else:
            args.append(item)
    path = args[0] if args else INPUT_CSV

    detector = FlipDiagnoser(path)
    detector.print_report()
    if not ask:
        return 0
    if not sys.stdin.isatty():
        print('\n非交互环境，跳过删除询问；需要时可调用 '
              'FlipDiagnoser(...).interactive_cleanup()。')
        return 0
    detector.interactive_cleanup()
    return 0


if __name__ == '__main__':
    sys.exit(main())
