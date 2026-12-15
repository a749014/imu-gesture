# sliding_window_features.py
"""Fixed-grid (2 s @ 200 Hz) sequence + global IMU gesture feature extraction.

Pipeline position: run last, after cleaning (spike removal, low-pass filtering,
gravity removal / gyro de-biasing). Every blank-line group of the input CSV is
ONE complete gesture execution and becomes exactly one sample row in every
output file; output files keep the same blank-line grouping as the input.

Why a fixed grid is mandatory
-----------------------------
The source timestamps are BLE packet arrival stamps, not sample times: 86% of
consecutive differences are below 1 ms (8 samples per packet) and the rest are
25-100 ms packet gaps. Interpolating on those stamps would freeze eight samples
at one instant and then jump tens of milliseconds, which destroys every
frequency, phase and stage feature. The row index is the real sample counter,
so each group first gets an index-based uniform time axis

    t_i = i * span / (n - 1)

and is then placed on the fixed grid ``arange(N) / FS`` with N = WIN_SEC * FS.

Windowing policy (see CONFIG)
-----------------------------
* ``stretch`` (``STRETCH_RATIO`` of the groups, stratified by MovementId): the
  whole group span is mapped onto the window, so no data is lost and the time
  scale changes by at most a few percent.
* ``pad`` (remaining short groups): the real time scale is kept, missing samples
  are zero-filled and the head/tail split is random.
* ``truncate`` (remaining long groups): the real time scale is kept and a random
  window is cut inside the group.

Every output CSV has the header ``MovementId,<features>`` and features whose
return length differs are written to different files.
"""
import argparse
import csv
import os
import warnings
from collections import Counter, defaultdict

import numpy as np
import pywt
from scipy import ndimage, signal, stats

from gravity_removal import remove_gravity
from imu_common import (ACC_COLS, ANGLE_COLS, GYRO_COLS, load_groups,
                        print_group_summary)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# CONFIG - everything that may be tuned lives here (or is overridable by CLI).
# ---------------------------------------------------------------------------
CONFIG = {
    # Input CSV (blank-line grouped) and output directory.
    'input': os.path.join(HERE, 'cleaned_imu_merged.csv'),
    'out_dir': os.path.join(HERE, 'features'),

    # Fixed window: WIN_SEC * FS samples on a strict uniform grid.
    'fs': 200.0,
    'win_sec': 2.0,

    # Fraction of groups whose whole span is stretched onto the window.
    'stretch_ratio': 0.6,
    'seed': 0,

    # Number of equal stages used by the stage feature block (W1..W4).
    'n_stages': 4,

    # Feature blocks: set a flag to False to skip it (and its output file).
    'extract': {
        'sequence': True,
        'global_stats': True,
        'spectral': True,
        'wavelet': True,
        'events': True,
        'stage4': True,
        'bookkeeping': True,
        'stft': False,          # STFT matrix is not written by default
    },

    # Individual sequence files (each is a different flattened width).
    'sequence': {
        'lin_acc': True,
        'gyro': True,
        'angle_rel': True,
        'magnitude': True,
        'axis_projection': True,
        'jerk': True,
        'gyro_rate': True,
        'masks': True,
    },

    # Active-motion detection used to restrict the global statistics. The
    # absolute thresholds are exceeded by the sensor noise floor, so they are
    # raised to ``rel_frac`` of each group's own 95th percentile when needed.
    'active': {
        'acc_thr_g': 0.02,      # |a_lin| threshold in g (absolute floor)
        'gyro_thr_dps': 3.0,    # |gyro| threshold in deg/s (absolute floor)
        'rel_frac': 0.15,       # fraction of the group's p95 magnitude
        'close_sec': 0.05,      # morphological closing to bridge short holes
        'min_samples': 8,       # fall back to the whole window below this
    },

    # Input preprocessing. ``cleaned_imu_merged.csv`` is produced by clean_imu.py,
    # which already removed gravity (Acc* holds linear acceleration) and
    # denoised with a wavelet; gravity removal is only repeated for raw inputs.
    'preprocess': {
        'gravity_already_removed': True,
        'remove_gyro_bias': True,
    },

    # Gyro bias: median over the opening rest of every group per recording.
    'gyro_bias': {'static_sec': 0.15},

    # Spectral settings (the data was low-passed at 15 Hz, bands stay below it).
    'spectral': {
        'fmin': 0.5,
        'fmax': 25.0,
        'rolloff': 0.85,
        'frame': 128,
        'hop': 64,
        'bands': [(0.5, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 12.0),
                  (12.0, 20.0)],
    },

    # Wavelet settings.
    'wavelet': {'name': 'db4', 'packet_level': 3, 'coef_level': 4},

    # Autocorrelation: only the maximum and its lag are kept.
    'autocorr': {'min_lag_sec': 0.05, 'max_lag_sec': 0.8},

    # Event detection on the principal-axis projection.
    'peaks': {'prom_frac': 0.15, 'min_dist_sec': 0.10, 'zc_hysteresis': 0.10},
}


# ---------------------------------------------------------------------------
# Resampling onto the fixed grid
# ---------------------------------------------------------------------------
def unwrap_angles(ang):
    """Remove 360-degree jumps from the three attitude channels.

    Parameters:
        ang: ``(N, 3)`` attitude angles in degrees.

    Returns:
        ``(N, 3)`` float array with every channel unwrapped.

    Example:
        unwrap_angles(np.array([[0., 0., 179.], [0., 0., -179.]]))[:, 2]
        # array([179., 181.])
    """
    out = np.array(ang, dtype=float, copy=True)
    for k in range(out.shape[1]):
        out[:, k] = np.unwrap(out[:, k], period=360.0)
    return out


def _interp_cols(xp, arr, tq):
    """Linearly interpolate every column of ``arr`` onto the query times.

    Parameters:
        xp: Monotonic source time axis, length ``n``.
        arr: ``(n, C)`` sample values.
        tq: Query times (values outside ``xp`` are clamped).

    Returns:
        ``(len(tq), C)`` interpolated array.

    Example:
        _interp_cols(np.arange(3.), np.arange(6.).reshape(3, 2), [0., 2.])
    """
    return np.column_stack([np.interp(tq, xp, arr[:, k])
                            for k in range(arr.shape[1])])


def resample_group(sub, mode, rng, fs, win_sec):
    """Place one action group on the fixed ``win_sec * fs`` uniform grid.

    The source time axis is rebuilt from the row index because the raw stamps
    are BLE packet arrivals, then the requested windowing policy is applied.

    Parameters:
        sub: One group DataFrame from :func:`imu_common.load_groups`.
        mode: ``'stretch'`` maps the whole span onto the window, ``'pad'``
            keeps the real scale and zero-fills short groups, ``'truncate'``
            keeps the real scale and cuts a random window in long groups.
        rng: ``numpy.random.Generator`` driving the pad split / cut offset.
        fs: Target sampling rate in Hz.
        win_sec: Window length in seconds.

    Returns:
        Dict with ``acc``/``gyro``/``ang`` arrays of shape ``(N, 3)``,
        ``valid`` boolean mask, ``mode``, ``head``/``tail`` pad sample counts
        and ``start_off`` - the window offset inside the group, in seconds.

    Example:
        out = resample_group(groups[0][3], 'stretch', np.random.default_rng(0),
                             200.0, 2.0)
        out['acc'].shape            # (400, 3)
    """
    n_out = int(round(win_sec * fs))
    grid = np.arange(n_out) / fs
    acc = sub[ACC_COLS].to_numpy(float)
    gyro = sub[GYRO_COLS].to_numpy(float)
    ang = unwrap_angles(sub[ANGLE_COLS].to_numpy(float))

    n = len(sub)
    span = float(sub['t_sec'].iloc[-1] - sub['t_sec'].iloc[0])
    if not np.isfinite(span) or span <= 0:
        span = (n - 1) / fs
    t_src = np.linspace(0.0, span, n)          # index-based uniform time axis
    idx = np.arange(n, dtype=float)

    valid = np.ones(n_out, dtype=bool)
    head = tail = 0
    start_off = 0.0

    if mode == 'stretch':
        src = np.linspace(0.0, n - 1.0, n_out)
        acc_o = _interp_cols(idx, acc, src)
        gyro_o = _interp_cols(idx, gyro, src)
        ang_o = _interp_cols(idx, ang, src)
    elif mode == 'pad':
        n_in = int(min(int(np.floor(span * fs + 1e-9)) + 1, n_out))
        gap = n_out - n_in
        head = int(rng.integers(0, gap + 1))
        tail = gap - head
        tq = grid[head:head + n_in]
        acc_o = np.zeros((n_out, 3))
        gyro_o = np.zeros((n_out, 3))
        ang_o = np.zeros((n_out, 3))
        acc_o[head:head + n_in] = _interp_cols(t_src, acc, tq)
        gyro_o[head:head + n_in] = _interp_cols(t_src, gyro, tq)
        ang_o[head:head + n_in] = _interp_cols(t_src, ang, tq)
        valid[:head] = False
        valid[head + n_in:] = False
    else:                                       # 'truncate'
        n_full = max(int(np.floor(span * fs + 1e-9)) + 1, n_out)
        tq_full = np.arange(n_full) / fs
        off = int(rng.integers(0, n_full - n_out + 1)) if n_full > n_out else 0
        tq = tq_full[off:off + n_out]
        acc_o = _interp_cols(t_src, acc, tq)
        gyro_o = _interp_cols(t_src, gyro, tq)
        ang_o = _interp_cols(t_src, ang, tq)
        start_off = off / fs

    return {'acc': acc_o, 'gyro': gyro_o, 'ang': ang_o, 'valid': valid,
            'mode': mode, 'head': head, 'tail': tail, 'start_off': start_off}


def assign_modes(groups, stretch_ratio, seed, win_sec, fs):
    """Choose the windowing mode of every group (seeded, class-stratified).

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        stretch_ratio: Share of groups per MovementId that get stretched.
        seed: RNG seed; identical inputs always produce identical assignments.
        win_sec: Window length in seconds.
        fs: Target sampling rate in Hz.

    Returns:
        ``{group_id: 'stretch' | 'pad' | 'truncate'}``.

    Example:
        modes = assign_modes(groups, 0.6, 0, 2.0, 200.0)
    """
    rng = np.random.default_rng(seed)
    by_mid = defaultdict(list)
    span_of = {}
    for gid, mid, _rid, sub in groups:
        by_mid[mid].append(gid)
        span_of[gid] = float(sub['t_sec'].iloc[-1] - sub['t_sec'].iloc[0])

    win = win_sec - 0.5 / fs            # one sample of tolerance
    modes = {}
    for mid in sorted(by_mid):
        ids = np.array(by_mid[mid])
        rng.shuffle(ids)
        n_stretch = int(round(len(ids) * stretch_ratio))
        stretched = set(ids[:n_stretch].tolist())
        for gid in ids.tolist():
            if gid in stretched:
                modes[gid] = 'stretch'
            else:
                modes[gid] = 'pad' if span_of[gid] < win else 'truncate'
    return modes


def estimate_recording_bias(groups, static_sec=0.15, nominal_fs=200.0):
    """Estimate one gyro bias vector per recording from the quietest slice.

    Not every group starts at rest, so the bias of a group is taken from its
    least-moving ``static_sec`` window instead of its first samples. Pooling
    per recording and taking the median keeps a few contaminated groups from
    biasing the result.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        static_sec: Length of the rest window searched inside every group.
        nominal_fs: Fallback rate when a group has no usable time span.

    Returns:
        ``(bias_map, spread_map)`` - ``{recording_id: np.array([bx, by, bz])}``
        in deg/s plus the mean cross-group spread per recording, which shows
        how trustworthy the estimate is.

    Example:
        bias, spread = estimate_recording_bias(groups)
        clean = gyro - bias[recording_id]
    """
    per_rec = defaultdict(list)
    for _gid, _mid, rid, sub in groups:
        n = len(sub)
        span = float(sub['t_sec'].iloc[-1] - sub['t_sec'].iloc[0])
        fs_g = (n - 1) / span if span > 0 else nominal_fs
        k = int(max(5, round(static_sec * fs_g)))
        g = sub[GYRO_COLS].to_numpy(float)
        if n > k:
            moving = np.convolve(np.linalg.norm(g, axis=1), np.ones(k) / k,
                                 mode='valid')
            start = int(np.argmin(moving))
        else:
            start = 0
        per_rec[rid].append(g[start:start + k].mean(axis=0))

    bias_map, spread_map = {}, {}
    for rid, vals in per_rec.items():
        arr = np.vstack(vals)
        bias_map[rid] = np.median(arr, axis=0)
        spread_map[rid] = float(np.mean(arr.std(axis=0)))
    return bias_map, spread_map


# ---------------------------------------------------------------------------
# Signal derivation and masks
# ---------------------------------------------------------------------------
def mask_segments(mask):
    """Return the contiguous True runs of a boolean mask.

    Parameters:
        mask: 1-D boolean array.

    Returns:
        List of ``(start, stop)`` half-open index pairs.

    Example:
        mask_segments(np.array([0, 1, 1, 0, 1], bool))   # [(1, 3), (4, 5)]
    """
    m = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def longest_segment(segs):
    """Return the longest ``(start, stop)`` pair, or ``(0, 0)`` when empty.

    Example:
        longest_segment([(0, 10), (20, 45)])            # (20, 45)
    """
    return max(segs, key=lambda ab: ab[1] - ab[0]) if segs else (0, 0)


def masked_derivative(x, segs, fs):
    """Per-sample derivative inside each segment, zero everywhere else.

    Parameters:
        x: ``(N,)`` or ``(N, C)`` signal.
        segs: Contiguous segments returned by :func:`mask_segments`.
        fs: Sampling rate in Hz, used as the uniform spacing.

    Returns:
        Array shaped like ``x`` holding the derivative per unit second.

    Example:
        jerk = masked_derivative(a_lin, mask_segments(valid), 200.0)
    """
    out = np.zeros_like(x, dtype=float)
    for a, b in segs:
        if b - a >= 2:
            out[a:b] = np.gradient(x[a:b], 1.0 / fs, axis=0)
    return out


def principal_axis(v, active):
    """First principal component of a 3-axis signal and its energy share.

    Parameters:
        v: ``(N, 3)`` samples.
        active: Boolean mask restricting the PCA to the motion segment.

    Returns:
        ``(direction, ratio)`` - unit vector with a fixed sign convention (the
        largest excursion becomes positive) and lambda_1 / sum(lambda).

    Example:
        d, ratio = principal_axis(a_lin, active)
        p = a_lin @ d
    """
    sel = v[active] if active.sum() >= 3 else v
    if len(sel) < 3:
        return np.array([1.0, 0.0, 0.0]), 0.0
    cov = np.cov(sel - sel.mean(axis=0), rowvar=False)
    w, vec = np.linalg.eigh(np.atleast_2d(cov))
    d = vec[:, int(np.argmax(w))]
    proj = v @ d
    ref = proj[active] if active.sum() >= 3 else proj
    if len(ref) and abs(ref[int(np.argmax(np.abs(ref)))]) > 0:
        if ref[int(np.argmax(np.abs(ref)))] < 0:
            d = -d
    total = float(np.sum(w))
    return d, float(np.max(w) / total) if total > 0 else 0.0


def build_signals(res, bias, fs, active_cfg, preprocess):
    """Derive all analysis signals and masks for one resampled window.

    Parameters:
        res: Output of :func:`resample_group`.
        bias: Gyro bias vector in deg/s for the recording of this group.
        fs: Sampling rate in Hz.
        active_cfg: The ``CONFIG['active']`` dictionary.
        preprocess: The ``CONFIG['preprocess']`` dictionary.

    Returns:
        Dict with ``a_lin``, ``gyro``, ``ang_rel``, magnitudes, ``jerk``,
        ``gyro_rate``, ``p``, masks and the active segments.

    Example:
        sig = build_signals(res, bias[rid], 200.0, CONFIG['active'],
                            CONFIG['preprocess'])
        sig['p'].shape          # (400,)
    """
    valid = res['valid']
    acc, ang = res['acc'], res['ang']
    gyro = res['gyro'].copy()
    if preprocess['remove_gyro_bias']:
        gyro = gyro - np.asarray(bias, dtype=float)

    # clean_imu.py already removed gravity from the Acc columns, so the input is
    # linear acceleration and removing it again would inject a fake ~1 g term.
    if preprocess['gravity_already_removed']:
        a_lin = acc.copy()
    else:
        a_lin = remove_gravity(acc, ang, unit_is_g=True)
    a_lin[~valid] = 0.0
    gyro[~valid] = 0.0

    idx_valid = np.flatnonzero(valid)
    ref = ang[idx_valid[0]] if len(idx_valid) else ang[0]
    ang_rel = ang - ref
    ang_rel[~valid] = 0.0

    acc_mag = np.linalg.norm(a_lin, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    ref_a = float(np.percentile(acc_mag[valid], 95)) if valid.any() else 0.0
    ref_w = float(np.percentile(gyro_mag[valid], 95)) if valid.any() else 0.0
    thr_a = max(active_cfg['acc_thr_g'], active_cfg['rel_frac'] * ref_a)
    thr_w = max(active_cfg['gyro_thr_dps'], active_cfg['rel_frac'] * ref_w)
    motion = ((acc_mag > thr_a) | (gyro_mag > thr_w)) & valid
    if active_cfg['close_sec'] > 0:
        k = max(1, int(round(active_cfg['close_sec'] * fs)))
        motion = ndimage.binary_closing(motion, structure=np.ones(k, bool),
                                        border_value=0)
    active = motion & valid
    if active.sum() < active_cfg['min_samples']:
        active = valid.copy()
    segs = mask_segments(active)

    # Derivatives use the whole valid region so the active edges keep context.
    valid_segs = mask_segments(valid)
    jerk = masked_derivative(a_lin, valid_segs, fs)
    gyro_rate = masked_derivative(gyro, valid_segs, fs)
    jerk[~active] = 0.0
    gyro_rate[~active] = 0.0

    axis_dir, axis_ratio = principal_axis(a_lin, active)
    p = a_lin @ axis_dir

    return {
        'a_lin': a_lin, 'gyro': gyro, 'ang_rel': ang_rel,
        'acc_mag': acc_mag, 'gyro_mag': gyro_mag,
        'jerk': jerk, 'jerk_mag': np.linalg.norm(jerk, axis=1),
        'gyro_rate': gyro_rate, 'gyro_rate_mag': np.linalg.norm(gyro_rate, axis=1),
        'p': p, 'axis_dir': axis_dir, 'axis_ratio': axis_ratio,
        'active': active, 'valid': valid, 'segs': segs,
    }


# ---------------------------------------------------------------------------
# Global single-value statistics
# ---------------------------------------------------------------------------
def segment_stats(x, segs, dt, signed=True):
    """Mean .. max|dx| statistics of one signal over the active segments.

    Parameters:
        x: 1-D signal.
        segs: Contiguous active segments (``(start, stop)`` pairs).
        dt: Sample spacing in seconds, used for the AUC integrals.
        signed: Keep the signed AUC; magnitudes pass ``False``.

    Returns:
        Ordered dict of scalars (per-signal return length is always 1).

    Example:
        segment_stats(sig['acc_mag'], sig['segs'], 0.005)['rms']
    """
    if segs:
        vals = np.concatenate([x[a:b] for a, b in segs])
        diffs = np.concatenate([np.diff(x[a:b]) for a, b in segs])
    else:
        vals = np.array([0.0])
        diffs = np.array([0.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        skew = float(stats.skew(vals))
        kurt = float(stats.kurtosis(vals))
    out = {
        'mean': float(np.mean(vals)),
        'std': float(np.std(vals)),
        'range': float(np.ptp(vals)),
        'iqr': float(np.percentile(vals, 75) - np.percentile(vals, 25)),
        'skew': skew,
        'kurt': kurt,
        'rms': float(np.sqrt(np.mean(vals ** 2))),
        'absauc': float(np.sum(np.abs(vals)) * dt),
        'absmax': float(np.max(np.abs(vals))),
        'drms': float(np.sqrt(np.mean(diffs ** 2))),
        'dmad': float(np.mean(np.abs(diffs))),
        'dmax': float(np.max(np.abs(diffs))),
    }
    if signed:
        out['auc'] = float(np.sum(vals) * dt)
    return out


def spectral_features(x, fs, cfg):
    """Spectral summary of one contiguous signal (one value per feature).

    Parameters:
        x: 1-D signal, at least ~32 samples.
        fs: Sampling rate in Hz.
        cfg: The ``CONFIG['spectral']`` dictionary.

    Returns:
        Dict with dominant frequency, centroid, bandwidth, rolloff, flatness,
        entropy, flux (mean/max/std) and band energy ratios.

    Example:
        spectral_features(sig['acc_mag'][a:b], 200.0, CONFIG['spectral'])
    """
    keys = (['domfreq', 'centroid', 'bandwidth', 'rolloff', 'flatness',
             'entropy', 'flux_mean', 'flux_max', 'flux_std'] +
            [f'band{k + 1}' for k in range(len(cfg['bands']))])
    if len(x) < 32:
        return {k: 0.0 for k in keys}

    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    band = (freq >= cfg['fmin']) & (freq <= cfg['fmax'])
    if not band.any() or spec[band].sum() <= 0:
        return {k: 0.0 for k in keys}

    f, p = freq[band], spec[band]
    total = p.sum()
    centroid = float((f * p).sum() / total)
    bandwidth = float(np.sqrt(((f - centroid) ** 2 * p).sum() / total))
    cum = np.cumsum(p) / total
    rolloff = float(f[min(np.searchsorted(cum, cfg['rolloff']), len(f) - 1)])
    eps = 1e-12
    flatness = float(np.exp(np.mean(np.log(p + eps))) / (p.mean() + eps))
    prob = p / total
    entropy = float(-(prob * np.log(prob + eps)).sum() / np.log(len(prob)))

    frame, hop = int(cfg['frame']), int(cfg['hop'])
    mags = [np.abs(np.fft.rfft(x[s:s + frame] * np.hanning(frame)))
            for s in range(0, n - frame + 1, hop)] if n >= frame + hop else []
    if len(mags) >= 2:
        d = np.linalg.norm(np.diff(np.vstack(mags), axis=0), axis=1)
        flux_mean, flux_max, flux_std = (float(d.mean()), float(d.max()),
                                         float(d.std()))
    else:
        flux_mean = flux_max = flux_std = 0.0

    out = {'domfreq': float(f[int(np.argmax(p))]), 'centroid': centroid,
           'bandwidth': bandwidth, 'rolloff': rolloff, 'flatness': flatness,
           'entropy': entropy, 'flux_mean': flux_mean, 'flux_max': flux_max,
           'flux_std': flux_std}
    for k, (lo, hi) in enumerate(cfg['bands'], start=1):
        sel = (freq >= lo) & (freq < hi)
        out[f'band{k}'] = float(spec[sel].sum() / total)
    return out


def _safe_level(n, name, requested):
    """Largest wavelet level that does not overflow a signal of length ``n``.

    Parameters:
        n: Number of samples available.
        name: Wavelet name, e.g. ``'db4'``.
        requested: Level asked for by the configuration.

    Returns:
        ``min(requested, dwt_max_level(n, wavelet))``, never negative.

    Example:
        _safe_level(400, 'db4', 4)     # 4
        _safe_level(40, 'db4', 4)      # 2
    """
    wavelet = pywt.Wavelet(name)
    return int(max(0, min(requested, pywt.dwt_max_level(n, wavelet.dec_len))))


def wavelet_features(x, cfg):
    """Wavelet-packet sub-band energy ratios and per-level coefficient stats.

    Segments too short for the requested level return zeros instead of
    boundary-affected coefficients, so the column width stays fixed.

    Parameters:
        x: 1-D signal.
        cfg: The ``CONFIG['wavelet']`` dictionary.

    Returns:
        Dict with ``wpack_k`` energy ratios and ``wcoef_L{level}_*`` scalars.

    Example:
        wavelet_features(sig['acc_mag'][a:b], CONFIG['wavelet'])
    """
    n = len(x)
    name = cfg['name']
    level = int(cfg['packet_level'])
    self_ok = _safe_level(n, name, level) >= level

    e = np.zeros(2 ** level)
    if self_ok:
        wp = pywt.WaveletPacket(data=np.asarray(x, float), wavelet=name,
                                mode='symmetric', maxlevel=level)
        nodes = wp.get_level(level, order='freq')
        e = np.array([float(np.sum(node.data ** 2)) for node in nodes])
        if e.sum() > 0:
            e = e / e.sum()
    out = {f'wpack_{k}': float(v) for k, v in enumerate(e)}

    cl = int(cfg['coef_level'])
    for lvl in range(1, cl + 1):
        out[f'wcoef_L{lvl}_meanabs'] = 0.0
        out[f'wcoef_L{lvl}_std'] = 0.0
    if _safe_level(n, name, cl) >= cl:
        coeffs = pywt.wavedec(np.asarray(x, float), name, level=cl)
        for j, c in enumerate(coeffs[1:], start=1):
            lvl = cl - j + 1
            out[f'wcoef_L{lvl}_meanabs'] = float(np.mean(np.abs(c)))
            out[f'wcoef_L{lvl}_std'] = float(np.std(c))
    return out


def autocorr_features(x, fs, cfg):
    """Largest normalised autocorrelation in the allowed lag range and its lag.

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cfg: The ``CONFIG['autocorr']`` dictionary.

    Returns:
        ``{'ac_max': value, 'ac_lag': seconds}``.

    Example:
        autocorr_features(seg, 200.0, CONFIG['autocorr'])
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 8 or not np.any(x):
        return {'ac_max': 0.0, 'ac_lag': 0.0}
    ac = np.correlate(x, x, 'full')[n - 1:]
    if ac[0] <= 0:
        return {'ac_max': 0.0, 'ac_lag': 0.0}
    ac = ac / ac[0]
    lo = max(1, int(round(cfg['min_lag_sec'] * fs)))
    hi = min(n - 1, int(round(cfg['max_lag_sec'] * fs)))
    if hi <= lo:
        return {'ac_max': 0.0, 'ac_lag': 0.0}
    k = int(np.argmax(ac[lo:hi + 1])) + lo
    return {'ac_max': float(ac[k]), 'ac_lag': float(k / fs)}


def phase_difference(x, y, fs, fmin=0.5, fmax=25.0):
    """Cross-spectral phase between two signals at their dominant frequency.

    Parameters:
        x, y: Equal-length 1-D signals.
        fs: Sampling rate in Hz.
        fmin, fmax: Frequency range searched for the dominant peak.

    Returns:
        Phase in radians (0 when the inputs are too short or flat).

    Example:
        phase_difference(sig['a_lin'][a:b, 0], sig['gyro'][a:b, 2], 200.0)
    """
    n = len(x)
    if n < 32 or n != len(y):
        return 0.0
    w = np.hanning(n)
    xf = np.fft.rfft((x - x.mean()) * w)
    yf = np.fft.rfft((y - y.mean()) * w)
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    sel = (freq >= fmin) & (freq <= fmax)
    if not sel.any():
        return 0.0
    power = np.abs(xf[sel] * np.conj(yf[sel]))
    k = int(np.argmax(power))
    return float(np.angle(xf[sel][k] * np.conj(yf[sel][k])))


def _pearson(x, y):
    """Pearson correlation that returns 0 instead of NaN for flat signals.

    Example:
        _pearson(np.arange(5.), np.arange(5.) ** 2)
    """
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt(np.sum(xc ** 2) * np.sum(yc ** 2))
    return float(np.sum(xc * yc) / den) if den > 0 else 0.0


def global_features(sig, fs, cfg):
    """Build every single-value global feature of one window.

    Statistics are computed inside the active motion segment only; each
    computed object (axis or magnitude) returns exactly one value per feature.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: The full CONFIG dictionary.

    Returns:
        Ordered dict of scalar features.

    Example:
        feats = global_features(sig, 200.0, CONFIG)
        feats['gyro_z_rms']
    """
    dt = 1.0 / fs
    segs = sig['segs']
    active = sig['active']
    valid = sig['valid']
    a_lin, gyro = sig['a_lin'], sig['gyro']
    ang_rel = sig['ang_rel']

    named = {'lin_x': a_lin[:, 0], 'lin_y': a_lin[:, 1], 'lin_z': a_lin[:, 2],
             'gyro_x': gyro[:, 0], 'gyro_y': gyro[:, 1],
             'gyro_z': gyro[:, 2]}
    mags = {'am': sig['acc_mag'], 'wm': sig['gyro_mag'], 'p': sig['p'],
            'jm': sig['jerk_mag'], 'dm': sig['gyro_rate_mag']}

    feats = {}
    for name, x in named.items():
        for k, v in segment_stats(x, segs, dt).items():
            feats[f'{name}_{k}'] = v
    for name, x in mags.items():
        for k, v in segment_stats(x, segs, dt, signed=(name == 'p')).items():
            feats[f'{name}_{k}'] = v

    # --- angle scalars: net rotation, path length, principal axis, signed area
    last = int(np.flatnonzero(valid)[-1]) if valid.any() else -1
    for j, ax in enumerate('xyz'):
        feats[f'angle_rel_final_{ax}'] = float(ang_rel[last, j]) if last >= 0 else 0.0
    for j, ax in enumerate('xyz'):
        d = (np.concatenate([np.diff(ang_rel[a:b, j]) for a, b in segs])
             if segs else np.array([0.0]))
        feats[f'angle_abs_cum_{ax}'] = float(np.abs(d).sum())
    rot_dir, _rot_ratio = principal_axis(gyro, active)
    w_proj = gyro @ rot_dir
    feats['rot_total_deg'] = float(np.abs(w_proj[active]).sum() * dt)
    feats['rot_signed_deg'] = float(w_proj[active].sum() * dt)

    # --- strength scalars
    feats['active_duration_s'] = float(active.sum() * dt)
    feats['axis_energy_ratio'] = float(sig['axis_ratio'])
    for tag, arr in (('jerk', sig['jerk_mag']), ('angrate', sig['gyro_rate_mag'])):
        feats[f'{tag}_peak'] = float(np.max(arr[active])) if active.any() else 0.0
        feats[f'{tag}_rms'] = (float(np.sqrt(np.mean(arr[active] ** 2)))
                               if active.any() else 0.0)

    # --- acc / gyro correlation and phase difference (3 x 3 pairs)
    a_seg = (np.concatenate([a_lin[a:b] for a, b in segs]) if segs else a_lin)
    g_seg = (np.concatenate([gyro[a:b] for a, b in segs]) if segs else gyro)
    s, e = longest_segment(segs)
    for i, ax in enumerate('xyz'):
        for j, gx in enumerate('xyz'):
            feats[f'corr_lin{ax}_gyro{gx}'] = _pearson(a_seg[:, i], g_seg[:, j])
            feats[f'phase_lin{ax}_gyro{gx}'] = phase_difference(
                a_lin[s:e, i], gyro[s:e, j], fs,
                cfg['spectral']['fmin'], cfg['spectral']['fmax'])

    # --- autocorrelation: maximum value and its lag only
    for name, x in mags.items():
        for k, v in autocorr_features(x[s:e], fs, cfg['autocorr']).items():
            feats[f'{name}_{k}'] = v

    # --- spectral summary (one value per signal and feature)
    if cfg['extract']['spectral']:
        for name, x in mags.items():
            for k, v in spectral_features(x[s:e], fs, cfg['spectral']).items():
                feats[f'{name}_{k}'] = v

    # --- wavelet packet energies and coefficient statistics
    if cfg['extract']['wavelet']:
        for name in ('am', 'wm', 'p'):
            for k, v in wavelet_features(mags[name][s:e], cfg['wavelet']).items():
                feats[f'{name}_{k}'] = v

    # --- bookkeeping so a window can be traced back to its preprocessing
    if cfg['extract']['bookkeeping']:
        feats['win_mode'] = {'stretch': 0, 'pad': 1, 'truncate': 2}[sig['mode']]
        feats['pad_head_n'] = int(sig['head'])
        feats['pad_tail_n'] = int(sig['tail'])
    return feats


# ---------------------------------------------------------------------------
# Events, stage features
# ---------------------------------------------------------------------------
def event_features(sig, fs, cfg):
    """Fixed-length event descriptors of the principal-axis projection.

    The projection is de-trended, lightly smoothed and analysed with a
    hysteresis zero-crossing counter plus prominence-based peak picking, so the
    returned values never form a variable-length list.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: The ``CONFIG['peaks']`` dictionary.

    Returns:
        Ordered dict of 23 scalars (counts, times, amplitudes, flags).

    Example:
        event_features(sig, 200.0, CONFIG['peaks'])['n_peaks']
    """
    p, valid, active = sig['p'], sig['valid'], sig['active']
    n = len(p)
    out = {k: 0.0 for k in (
        'zcr_hz', 'n_reversals', 'rev1_t', 'rev2_t', 'rev1_dir', 'rev2_dir',
        'n_peaks', 'pk1_t', 'pk1_rel', 'pk1_amp', 'pk1_prom', 'pk1_width',
        'pk1_rise', 'pk1_fall', 'pk2_exists', 'pk2_t', 'pk2_amp', 'pk2_width',
        'pk_interval', 'pos1_t', 'neg1_t', 'pk1_sign', 'posneg_order')}
    if not active.any() or not np.any(p):
        return out

    pc = np.where(valid, p, 0.0).astype(float)
    pc = pc - pc[active].mean()
    pc = ndimage.uniform_filter1d(pc, size=5, mode='nearest')
    amp = float(np.max(np.abs(pc[active])))
    if amp <= 0:
        return out

    # Hysteresis zero crossings: count sign changes that clear ``eps``.
    eps = float(cfg['zc_hysteresis']) * amp
    crossings, state = [], 0
    for i in np.flatnonzero(valid):
        if pc[i] > eps:
            if state == -1:
                crossings.append(i)
            state = 1
        elif pc[i] < -eps:
            if state == 1:
                crossings.append(i)
            state = -1
    active_dur = float(active.sum() / fs)
    out['zcr_hz'] = len(crossings) / active_dur if active_dur > 0 else 0.0

    # Prominence-based extrema; peaks and troughs merge into turning points.
    dist = max(1, int(round(cfg['min_dist_sec'] * fs)))
    prom = cfg['prom_frac'] * amp
    pos, prop_p = signal.find_peaks(pc, prominence=prom, distance=dist, width=0)
    neg, prop_n = signal.find_peaks(-pc, prominence=prom, distance=dist, width=0)
    turns = sorted(
        [(int(i), 1, float(prop_p['prominences'][k]), float(prop_p['widths'][k]))
         for k, i in enumerate(pos)] +
        [(int(i), -1, float(prop_n['prominences'][k]), float(prop_n['widths'][k]))
         for k, i in enumerate(neg)])
    turns = [t for t in turns if valid[t[0]] and active[t[0]]]
    out['n_peaks'] = len(turns)

    if turns:
        i1, s1, pr1, w1 = turns[0]
        prev_cross = [c for c in crossings if c < i1]
        next_cross = [c for c in crossings if c > i1]
        out['pk1_t'] = i1 / fs
        out['pk1_rel'] = i1 / max(1, n - 1)
        out['pk1_amp'] = float(pc[i1])
        out['pk1_prom'] = pr1
        out['pk1_width'] = w1 / fs
        out['pk1_rise'] = (i1 - prev_cross[-1]) / fs if prev_cross else i1 / fs
        out['pk1_fall'] = (next_cross[0] - i1) / fs if next_cross else (n - 1 - i1) / fs
        out['pk1_sign'] = float(s1)
    if len(turns) >= 2:
        i2, _s2, _pr2, w2 = turns[1]
        out['pk2_exists'] = 1.0
        out['pk2_t'] = i2 / fs
        out['pk2_amp'] = float(pc[i2])
        out['pk2_width'] = w2 / fs
        out['pk_interval'] = (i2 - turns[0][0]) / fs
        out['n_reversals'] = len(turns) - 1
        out['rev1_t'] = i2 / fs
        out['rev1_dir'] = float(turns[1][1])
        if len(turns) >= 3:
            out['rev2_t'] = turns[2][0] / fs
            out['rev2_dir'] = float(turns[2][1])

    pos_t = [t[0] for t in turns if t[1] > 0]
    neg_t = [t[0] for t in turns if t[1] < 0]
    if pos_t:
        out['pos1_t'] = pos_t[0] / fs
    if neg_t:
        out['neg1_t'] = neg_t[0] / fs
    if pos_t and neg_t:
        out['posneg_order'] = 1.0 if pos_t[0] < neg_t[0] else -1.0
    return out


def stage_features(sig, fs, cfg):
    """RMS, signed AUC and relative-angle increments of the W1..Wn stages.

    Stage statistics only use valid (non-padded) samples, so a zero-filled tail
    does not drag the RMS of the last stage towards zero.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: The full CONFIG dictionary.

    Returns:
        Ordered dict with ``n_stages`` values per signal and feature.

    Example:
        stage_features(sig, 200.0, CONFIG)['stage1_rms_am']
    """
    n_stages = int(cfg['n_stages'])
    n = len(sig['active'])
    edges = np.linspace(0, n, n_stages + 1).astype(int)
    dt = 1.0 / fs
    signals = {'am': sig['acc_mag'], 'wm': sig['gyro_mag'], 'p': sig['p'],
               'jm': sig['jerk_mag'], 'dm': sig['gyro_rate_mag']}
    out = {}
    prev_ang = np.zeros(3)
    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        mask = sig['valid'][a:b]
        for name, x in signals.items():
            seg = x[a:b][mask]
            out[f'stage{k + 1}_rms_{name}'] = (
                float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)
            out[f'stage{k + 1}_auc_{name}'] = (
                float(np.sum(seg) * dt) if len(seg) else 0.0)
        idx = np.flatnonzero(mask)
        cur = sig['ang_rel'][a + idx[-1]] if len(idx) else prev_ang
        for j, ax in enumerate('xyz'):
            out[f'stage{k + 1}_dang_{ax}'] = float(cur[j] - prev_ang[j])
        prev_ang = cur

    # Positive and negative peak of the projection inside each stage.
    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        seg = sig['p'][a:b][sig['valid'][a:b]]
        out[f'stage{k + 1}_p_posmax'] = float(seg.max()) if len(seg) else 0.0
        out[f'stage{k + 1}_p_negmin'] = float(seg.min()) if len(seg) else 0.0
    return out


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def format_number(value):
    """Format a feature value compactly (integers stay integers).

    Parameters:
        value: Number produced by the extractor.

    Returns:
        String with at most six significant digits; non-finite values become 0.

    Example:
        format_number(1.23456789)    # '1.23457'
        format_number(3)             # '3'
    """
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    v = float(value)
    if not np.isfinite(v):
        return '0'
    return f'{v:.6g}'


def sequence_columns(cfg, n_out):
    """Column names of every enabled sequence file (axis-major flattening).

    Parameters:
        cfg: The full CONFIG dictionary.
        n_out: Number of samples per window.

    Returns:
        ``{file_stem: [column names]}`` in the same order as the values built
        by :func:`process_group`.

    Example:
        cols = sequence_columns(CONFIG, 400)
        len(cols['seq_lin_acc'])      # 1200
    """
    cols = {}
    on = cfg['sequence']
    axes = 'xyz'
    if on['lin_acc']:
        cols['seq_lin_acc'] = [f'lin_acc_{ax}_{i:04d}'
                               for ax in axes for i in range(n_out)]
    if on['gyro']:
        cols['seq_gyro'] = [f'gyro_{ax}_{i:04d}'
                            for ax in axes for i in range(n_out)]
    if on['angle_rel']:
        cols['seq_angle_rel'] = [f'angle_rel_{ax}_{i:04d}'
                                 for ax in axes for i in range(n_out)]
    if on['magnitude']:
        cols['seq_magnitude'] = ([f'lin_acc_mag_{i:04d}' for i in range(n_out)] +
                                 [f'gyro_mag_{i:04d}' for i in range(n_out)])
    if on['axis_projection']:
        cols['seq_axis_projection'] = [f'axis_proj_{i:04d}'
                                       for i in range(n_out)]
    if on['jerk']:
        cols['seq_jerk'] = ([f'jerk_{ax}_{i:04d}' for ax in axes
                             for i in range(n_out)] +
                            [f'jerk_mag_{i:04d}' for i in range(n_out)])
    if on['gyro_rate']:
        cols['seq_gyro_rate'] = ([f'gyro_rate_{ax}_{i:04d}' for ax in axes
                                  for i in range(n_out)] +
                                 [f'gyro_rate_mag_{i:04d}' for i in range(n_out)])
    if on['masks']:
        cols['seq_masks'] = ([f'active_mask_{i:04d}' for i in range(n_out)] +
                             [f'loss_mask_{i:04d}' for i in range(n_out)])
    return cols


def _flatten(arr):
    """Return a 2-D array flattened axis-major (x block, then y, then z).

    Example:
        _flatten(np.arange(6.).reshape(2, 3)).shape      # (6,)
    """
    a = np.asarray(arr, dtype=float)
    return a.T.reshape(-1) if a.ndim == 2 else a.reshape(-1)


class BlockCsvWriter:
    """Write a CSV whose row groups are separated by one blank line."""

    def __init__(self, path, columns):
        """Open the file, write the shared header and remember the columns.

        Parameters:
            path: Destination CSV path.
            columns: Feature column names (the ``MovementId`` label is
                prepended automatically).

        Example:
            w = BlockCsvWriter('features/x.csv', ['a', 'b'])
        """
        self.path = path
        self.columns = list(columns)
        self.rows = 0
        self._handle = open(path, 'w', newline='', encoding='utf-8')
        self._writer = csv.writer(self._handle)
        self._writer.writerow(['MovementId'] + self.columns)

    def write_group(self, movement_id, values):
        """Write one group row followed by the blank separator line.

        Parameters:
            movement_id: MovementId label of the group.
            values: Feature values, positionally aligned with ``columns``.

        Example:
            w.write_group(3, [0.1, -2.0])
        """
        row = ([format_number(int(movement_id))] +
               [format_number(v) for v in values])
        self._writer.writerow(row)
        self._writer.writerow([])
        self.rows += 1

    def close(self):
        """Flush and close the underlying file handle."""
        self._handle.close()


# ---------------------------------------------------------------------------
# Per-group extraction
# ---------------------------------------------------------------------------
def process_group(sub, mid, rid, mode, rng, bias_map, cfg):
    """Resample one group and build every feature block for that window.

    Parameters:
        sub: One group DataFrame from :func:`imu_common.load_groups`.
        mid: MovementId of the group.
        rid: Recording id (selects the gyro bias).
        mode: Windowing mode returned by :func:`assign_modes`.
        rng: Per-group ``numpy.random.Generator``.
        bias_map: ``{recording_id: bias}`` from :func:`estimate_recording_bias`.
        cfg: The full CONFIG dictionary.

    Returns:
        Dict with ``seq``/``global``/``events``/``stage`` feature blocks and
        the MovementId label of the window.

    Example:
        out = process_group(groups[0][3], 1, 1, 'stretch',
                            np.random.default_rng(0), bias, CONFIG)
    """
    fs = cfg['fs']
    res = resample_group(sub, mode, rng, fs, cfg['win_sec'])
    bias = bias_map.get(rid, np.zeros(3))
    sig = build_signals(res, bias, fs, cfg['active'], cfg['preprocess'])
    sig['mode'], sig['head'], sig['tail'] = res['mode'], res['head'], res['tail']

    seq = {}
    on = cfg['sequence']
    if cfg['extract']['sequence']:
        if on['lin_acc']:
            seq['seq_lin_acc'] = _flatten(sig['a_lin'])
        if on['gyro']:
            seq['seq_gyro'] = _flatten(sig['gyro'])
        if on['angle_rel']:
            seq['seq_angle_rel'] = _flatten(sig['ang_rel'])
        if on['magnitude']:
            seq['seq_magnitude'] = np.concatenate([sig['acc_mag'],
                                                   sig['gyro_mag']])
        if on['axis_projection']:
            seq['seq_axis_projection'] = sig['p'].copy()
        if on['jerk']:
            seq['seq_jerk'] = np.concatenate([_flatten(sig['jerk']),
                                              sig['jerk_mag']])
        if on['gyro_rate']:
            seq['seq_gyro_rate'] = np.concatenate(
                [_flatten(sig['gyro_rate']), sig['gyro_rate_mag']])
        if on['masks']:
            loss = (~sig['valid']).astype(float)
            seq['seq_masks'] = np.concatenate([sig['active'].astype(float), loss])

    return {'seq': seq, 'mid': mid,
            'global': global_features(sig, fs, cfg),
            'events': (event_features(sig, fs, cfg['peaks'])
                       if cfg['extract']['events'] else {}),
            'stage': (stage_features(sig, fs, cfg)
                      if cfg['extract']['stage4'] else {})}


def run(groups, modes, bias_map, cfg, out_dir, verbose=True):
    """Extract features for every group and stream them into the CSV files.

    One row is written per group and per file, followed by a blank line, so the
    output keeps exactly the blank-line grouping of the input file.

    Parameters:
        groups: Output of :func:`imu_common.load_groups`.
        modes: ``{group_id: mode}`` from :func:`assign_modes`.
        bias_map: ``{recording_id: gyro bias}``.
        cfg: The full CONFIG dictionary.
        out_dir: Directory receiving the CSV files.
        verbose: Print progress and a final summary.

    Returns:
        ``(writers, nan_counts)`` - the CSV writers and per-column counts of
        non-finite values that were replaced by 0.

    Example:
        run(groups, modes, bias, CONFIG, CONFIG['out_dir'])
    """
    os.makedirs(out_dir, exist_ok=True)
    seq_cols = sequence_columns(cfg, int(round(cfg['win_sec'] * cfg['fs'])))
    writers, cols = {}, {}
    nan_counts = defaultdict(Counter)
    mode_counts = Counter()
    pads = {'head': [], 'tail': []}
    block_spec = [('global_scalars', 'global', cfg['extract']['global_stats']),
                  ('global_events', 'events', cfg['extract']['events']),
                  ('global_stage4', 'stage', cfg['extract']['stage4'])]
    block_spec = [(name, key) for name, key, on in block_spec if on]

    for k, (gid, mid, rid, sub) in enumerate(groups):
        rng = np.random.default_rng([cfg['seed'], gid])
        feats = process_group(sub, mid, rid, modes[gid], rng, bias_map, cfg)
        mode_counts[modes[gid]] += 1
        pads['head'].append(feats['global'].get('pad_head_n', 0))
        pads['tail'].append(feats['global'].get('pad_tail_n', 0))

        if not writers:
            for name, columns in seq_cols.items():
                cols[name] = columns
                writers[name] = BlockCsvWriter(
                    os.path.join(out_dir, f'{name}.csv'), columns)
            for name, key in block_spec:
                cols[name] = list(feats[key])
                writers[name] = BlockCsvWriter(
                    os.path.join(out_dir, f'{name}.csv'), cols[name])

        for name in seq_cols:
            writers[name].write_group(mid, feats['seq'][name])
        for name, key in block_spec:
            block = feats[key]
            for k2, value in block.items():
                if not np.isfinite(value):
                    nan_counts[name][k2] += 1
            writers[name].write_group(mid,
                                      [block.get(c, 0.0) for c in cols[name]])

        if verbose and (k + 1) % 200 == 0:
            print(f"  已处理 {k + 1}/{len(groups)} 组")

    for w in writers.values():
        w.close()

    if verbose and writers:
        print("\n=== 输出文件 ===")
        for name, w in writers.items():
            print(f"  {os.path.relpath(w.path, HERE):34s} "
                  f"{len(w.columns):5d} 列 + 1  {w.rows} 组")
        print("\n窗口模式:", dict(mode_counts))
        for side in ('head', 'tail'):
            arr = np.asarray(pads[side])
            print(f"  补零 {side}: 非零 {(arr > 0).sum()} 组, "
                  f"中位 {np.median(arr):.1f}, 最大 {arr.max()}")
        if nan_counts:
            print("\n非有限值已替换为 0 的列（前 10）:")
            flat = [(name, key, n) for name, c in nan_counts.items()
                    for key, n in c.items()]
            for name, key, n in sorted(flat, key=lambda t: -t[2])[:10]:
                print(f"  {name}.{key}: {n}")
        else:
            print("\n无非有限值。")
    return writers, nan_counts


def main():
    """Parse the CLI, load the groups and write every feature file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', default=CONFIG['input'], help='输入 CSV')
    parser.add_argument('--out-dir', default=CONFIG['out_dir'],
                        help='输出目录（默认 ./features）')
    parser.add_argument('--group', type=int, default=None,
                        help='只处理某个 MovementId')
    parser.add_argument('--seed', type=int, default=CONFIG['seed'])
    parser.add_argument('--stretch-ratio', type=float,
                        default=CONFIG['stretch_ratio'],
                        help='拉伸到整窗的组比例（默认 0.6）')
    parser.add_argument('--limit', type=int, default=None,
                        help='只处理前 N 组，用于快速自检')
    args = parser.parse_args()

    cfg = dict(CONFIG)
    cfg['seed'] = args.seed
    cfg['stretch_ratio'] = args.stretch_ratio

    groups = load_groups(args.path, group=args.group)
    if args.limit:
        groups = groups[:args.limit]
    if not groups:
        print('没有可用的数据组。')
        return
    print_group_summary(groups)

    modes = assign_modes(groups, cfg['stretch_ratio'], cfg['seed'],
                         cfg['win_sec'], cfg['fs'])
    bias_map, spread_map = estimate_recording_bias(
        groups, cfg['gyro_bias']['static_sec'], cfg['fs'])
    print(f"\n窗口: {cfg['win_sec']} s @ {cfg['fs']} Hz = "
          f"{int(round(cfg['win_sec'] * cfg['fs']))} 点, "
          f"拉伸比例 {cfg['stretch_ratio']:.0%}")
    print("陀螺零偏（按录制，取各组最静止 0.15 s 的中位；deg/s）:")
    for rid in sorted(bias_map):
        print(f"  录制 {rid}: " + ', '.join(f'{v:+.2f}' for v in bias_map[rid]) +
              f"   (组间离散 {spread_map[rid]:.2f})")

    run(groups, modes, bias_map, cfg, args.out_dir)


if __name__ == '__main__':
    main()
