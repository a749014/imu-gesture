"""Live 2 s @ 200 Hz feature extraction for WT9011DCL-BT50 gesture windows.

The offline training pipeline lives in ``data_wash/imu_pipeline``. This module
re-implements the *runtime* part of that pipeline for one already-resampled
window so the browser can stream Bluetooth samples and still feed the model the
exact 22 sequence channels + 382 global features it was trained on.

Reference behaviour copied from
``data_wash/imu_pipeline/sliding_window_features.py`` (2 s @ 200 Hz,
``stretch`` windowing, active-motion masks, spectral / wavelet / event / stage
blocks) and ``data_wash/imu_pipeline/clean_imu.py`` (db4 level-4 soft wavelet
denoising, then gravity removal with the fused AngleX/Y/Z).

Units used everywhere:
    * linear acceleration: g
    * angular velocity: deg/s
    * attitude angles: degrees
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pywt
from scipy import ndimage, signal, stats
from scipy.signal import butter, sosfilt, sosfiltfilt

# ---------------------------------------------------------------------------
# Configuration (mirrors the offline CONFIG blocks that affect a single row)
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "fs": 200.0,
    "win_sec": 2.0,
    "n_stages": 4,
    "extract": {
        "sequence": True,
        "global_stats": True,
        "spectral": True,
        "wavelet": True,
        "events": True,
        "stage4": True,
        "bookkeeping": True,
    },
    "active": {
        "acc_thr_g": 0.02,
        "gyro_thr_dps": 3.0,
        "rel_frac": 0.15,
        "close_sec": 0.05,
        "min_samples": 8,
    },
    "preprocess": {
        "gravity_already_removed": True,
        "remove_gyro_bias": True,
    },
    # Per-window per-channel z-score applied to the gravity-removed 6-axis
    # window (linear acc xyz + gyro xyz). Off by default so offline parity
    # checks stay bit-identical; the live server turns it on at runtime.
    "window_norm": {"enabled": False, "eps": 1e-6},
    "gyro_bias": {"static_sec": 0.15},
    "denoise": {
        "enabled": True,
        "wavelet": "db4",
        "level": 4,
        "mode": "soft",
        "threshold_scale": 1.0,
    },
    "gravity": {
        "method": "angle",
        "cutoff_hz": 0.5,
        "order": 2,
    },
    "spectral": {
        "fmin": 0.5,
        "fmax": 25.0,
        "rolloff": 0.85,
        "frame": 128,
        "hop": 64,
        "bands": [(0.5, 2.0), (2.0, 5.0), (5.0, 8.0), (8.0, 12.0), (12.0, 20.0)],
    },
    "wavelet": {"name": "db4", "packet_level": 3, "coef_level": 4},
    "autocorr": {"min_lag_sec": 0.05, "max_lag_sec": 0.8},
    "peaks": {"prom_frac": 0.15, "min_dist_sec": 0.10, "zc_hysteresis": 0.10},
}


def default_config() -> dict:
    """Return a deep copy of the runtime feature configuration.

    Returns:
        Independent configuration dict the caller may mutate.

    Example:
        cfg = default_config(); cfg['fs'] = 200.0
    """
    return copy.deepcopy(DEFAULT_CONFIG)


# ---------------------------------------------------------------------------
# Geometry, filtering and small signal helpers
# ---------------------------------------------------------------------------
def rpy_to_rotation(roll, pitch, yaw):
    """Build ZYX intrinsic (yaw-pitch-roll) rotation matrices.

    Parameters:
        roll, pitch, yaw: Degree-valued arrays of equal length.

    Returns:
        Array ``(N, 3, 3)`` mapping body vectors into the navigation frame.

    Example:
        R = rpy_to_rotation([0.0], [0.0], [0.0])
    """
    r, p, y = np.radians(roll), np.radians(pitch), np.radians(yaw)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    out = np.zeros((len(r), 3, 3))
    out[:, 0, 0] = cy * cp
    out[:, 0, 1] = cy * sp * sr - sy * cr
    out[:, 0, 2] = cy * sp * cr + sy * sr
    out[:, 1, 0] = sy * cp
    out[:, 1, 1] = sy * sp * sr + cy * cr
    out[:, 1, 2] = sy * sp * cr - cy * sr
    out[:, 2, 0] = -sp
    out[:, 2, 1] = cp * sr
    out[:, 2, 2] = cp * cr
    return out


def remove_gravity(acc_xyz, angles, g_value=1.0):
    """Remove the gravity projection from measured acceleration.

    Parameters:
        acc_xyz: ``(N, 3)`` measured acceleration in g.
        angles: ``(N, 3)`` roll/pitch/yaw in degrees.
        g_value: Gravity magnitude in the acceleration unit (1.0 for g).

    Returns:
        ``(N, 3)`` linear acceleration in g.

    Example:
        a_lin = remove_gravity(acc, angles)
    """
    acc_xyz = np.asarray(acc_xyz, float)
    angles = np.asarray(angles, float)
    gravity_nav = np.array([0.0, 0.0, float(g_value)])
    gravity_body = np.einsum(
        "nji,j->ni",
        rpy_to_rotation(angles[:, 0], angles[:, 1], angles[:, 2]),
        gravity_nav,
    )
    return acc_xyz - gravity_body


def lowpass_gravity_estimate(acc_xyz, fs, cutoff_hz=0.5, order=2):
    """Estimate gravity as the heavily low-passed acceleration.

    Used only when the sensor cannot supply attitude angles.

    Parameters:
        acc_xyz: ``(N, 3)`` acceleration in g.
        fs: Sampling rate in Hz.
        cutoff_hz: Low-pass cut-off used to isolate gravity.
        order: Butterworth order.

    Returns:
        ``(N, 3)`` gravity estimate in g.

    Example:
        grav = lowpass_gravity_estimate(acc, 200.0)
    """
    acc_xyz = np.asarray(acc_xyz, float)
    out = np.empty_like(acc_xyz)
    for axis in range(acc_xyz.shape[1]):
        out[:, axis] = butter_lowpass(acc_xyz[:, axis], fs, cutoff_hz, order=order)
    return out


def butter_lowpass(x, fs, cutoff_hz, order=4, zero_phase=True):
    """Low-pass one channel with a Butterworth filter.

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cutoff_hz: Cut-off frequency, clamped to ``0.45 * fs``.
        order: Filter order.
        zero_phase: Use forward/backward filtering when the window is long
            enough; otherwise fall back to the causal filter.

    Returns:
        Filtered signal with the same length as ``x``.

    Example:
        y = butter_lowpass(x, 200.0, 0.5, order=2)
    """
    x = np.asarray(x, dtype=float)
    nyq = 0.5 * float(fs)
    cutoff = float(min(cutoff_hz, 0.45 * fs))
    if cutoff <= 0 or nyq <= 0:
        return x.copy()
    sos = butter(int(order), cutoff / nyq, btype="low", output="sos")
    if zero_phase:
        try:
            return sosfiltfilt(sos, x)
        except ValueError:
            return sosfilt(sos, x)
    return sosfilt(sos, x)


def wavelet_denoise(x, wavelet="db4", level=4, mode="soft", threshold_scale=1.0):
    """Denoise one channel with Donoho's universal soft threshold.

    This is the same filter ``clean_imu.py`` applies before gravity removal.

    Parameters:
        x: 1-D signal.
        wavelet: PyWavelets mother wavelet name.
        level: Decomposition level, clipped to the maximum allowed level.
        mode: ``'soft'`` or ``'hard'`` thresholding.
        threshold_scale: Multiplier on ``sigma * sqrt(2 ln n)``.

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
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = float(threshold_scale) * sigma * np.sqrt(2.0 * np.log(len(x)))
    # A perfectly constant channel (common while the sensor rests) has
    # sigma = 0; pywt.threshold(c, 0, 'soft') would evaluate 0/0 and return
    # NaN, so leave the signal untouched in that case.
    if not np.isfinite(threshold) or threshold <= 0:
        return x
    coeffs[1:] = [pywt.threshold(c, value=threshold, mode=mode) for c in coeffs[1:]]
    out = pywt.waverec(coeffs, wavelet_obj)
    return out[: len(x)]


def unwrap_angles(ang):
    """Remove 360-degree jumps from the three attitude channels.

    Parameters:
        ang: ``(N, 3)`` attitude angles in degrees.

    Returns:
        ``(N, 3)`` unwrapped copy.

    Example:
        unwrap_angles(np.array([[0.0, 0.0, 179.0], [0.0, 0.0, -179.0]]))
    """
    out = np.array(ang, dtype=float, copy=True)
    for k in range(out.shape[1]):
        out[:, k] = np.unwrap(out[:, k], period=360.0)
    return out


def estimate_gyro_bias(gyro, fs, static_sec=0.15):
    """Estimate a per-window gyro bias from the quietest short slice.

    The offline pipeline pools this estimate per recording; live inference can
    only look inside the current window, so the quietest ``static_sec`` slice
    is used. This keeps the bias removal behaviour consistent.

    Parameters:
        gyro: ``(N, 3)`` angular velocity in deg/s.
        fs: Sampling rate in Hz.
        static_sec: Length of the rest window searched inside the signal.

    Returns:
        ``(3,)`` bias in deg/s.

    Example:
        bias = estimate_gyro_bias(gyro, 200.0)
    """
    gyro = np.asarray(gyro, float)
    n = len(gyro)
    k = int(max(5, round(static_sec * fs)))
    if n > k:
        moving = np.convolve(
            np.linalg.norm(gyro, axis=1), np.ones(k) / k, mode="valid"
        )
        start = int(np.argmin(moving))
    else:
        start = 0
    return gyro[start : start + k].mean(axis=0)


def _fill_nans(values):
    """Linearly fill NaN cells of a 2-D array in place-safe fashion.

    Parameters:
        values: ``(N, C)`` float array that may contain NaN.

    Returns:
        ``(N, C)`` array where each channel was linearly interpolated over
        finite samples; all-NaN channels become zeros.
    """
    values = np.asarray(values, dtype=float).copy()
    if values.ndim == 1:
        values = values[:, None]
    idx = np.arange(values.shape[0], dtype=float)
    for k in range(values.shape[1]):
        col = values[:, k]
        good = np.isfinite(col)
        if good.all():
            continue
        if good.sum() >= 2:
            col[~good] = np.interp(idx[~good], idx[good], col[good])
        elif good.sum() == 1:
            col[~good] = col[good][0]
        else:
            col[:] = 0.0
    return values


# ---------------------------------------------------------------------------
# Signal derivation and masks (same maths as the training extractor)
# ---------------------------------------------------------------------------
def mask_segments(mask):
    """Return the contiguous True runs of a boolean mask.

    Parameters:
        mask: 1-D boolean array.

    Returns:
        List of half-open ``(start, stop)`` pairs.

    Example:
        mask_segments(np.array([0, 1, 1, 0, 1], bool))   # [(1, 3), (4, 5)]
    """
    m = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def longest_segment(segs):
    """Return the longest ``(start, stop)`` pair, or ``(0, 0)``.

    Parameters:
        segs: Segment list from :func:`mask_segments`.

    Returns:
        The longest segment.

    Example:
        longest_segment([(0, 10), (20, 45)])             # (20, 45)
    """
    return max(segs, key=lambda ab: ab[1] - ab[0]) if segs else (0, 0)


def masked_derivative(x, segs, fs):
    """Per-sample derivative inside each segment, zero elsewhere.

    Parameters:
        x: ``(N,)`` or ``(N, C)`` signal.
        segs: Contiguous segments.
        fs: Sampling rate in Hz.

    Returns:
        Array shaped like ``x`` holding the derivative per second.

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
        ``(direction, ratio)`` with a sign convention that makes the largest
        active excursion positive.

    Example:
        d, ratio = principal_axis(a_lin, active)
    """
    sel = v[active] if active.sum() >= 3 else v
    if len(sel) < 3:
        return np.array([1.0, 0.0, 0.0]), 0.0
    sel = np.nan_to_num(np.asarray(sel, float), nan=0.0, posinf=0.0, neginf=0.0)
    cov = np.cov(sel - sel.mean(axis=0), rowvar=False)
    cov = np.nan_to_num(np.atleast_2d(cov), nan=0.0, posinf=0.0, neginf=0.0)
    if not np.isfinite(cov).all() or not np.any(cov):
        return np.array([1.0, 0.0, 0.0]), 0.0
    try:
        w, vec = np.linalg.eigh(cov)
    except np.linalg.LinAlgError:
        # Degenerate live windows (all samples identical) can fail LAPACK.
        return np.array([1.0, 0.0, 0.0]), 0.0
    d = vec[:, int(np.argmax(w))]
    d = np.nan_to_num(d, nan=1.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(d))
    if not np.isfinite(norm) or norm <= 0:
        return np.array([1.0, 0.0, 0.0]), 0.0
    d = d / norm
    proj = v @ d
    ref = proj[active] if active.sum() >= 3 else proj
    if len(ref) and abs(ref[int(np.argmax(np.abs(ref)))]) > 0:
        if ref[int(np.argmax(np.abs(ref)))] < 0:
            d = -d
    total = float(np.sum(w))
    return d, float(np.max(w) / total) if total > 0 else 0.0


def zscore_window_columns(values, eps=1e-6):
    """Standardise every column of one window to zero mean / unit std.

    Parameters:
        values: ``(N, C)`` array (one window, e.g. 400 x 6 linear acc + gyro).
        eps: Columns whose std is below ``eps`` are treated as constant
            (std forced to 1.0) so a flat channel cannot divide by zero.

    Returns:
        New ``(N, C)`` float array; all columns have mean 0 and std 1.

    Example:
        z = zscore_window_columns(np.ones((400, 6)) * np.arange(6))
    """
    arr = np.asarray(values, float)
    if arr.size == 0:
        return arr.copy()
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std = np.where(std < float(eps), 1.0, std)
    return (arr - mean) / std


def build_signals(a_lin, gyro, ang, fs, active_cfg, remove_bias=True,
                  window_norm=None):
    """Derive all analysis signals and masks for one 400-sample window.

    Parameters:
        a_lin: ``(N, 3)`` linear acceleration in g (gravity already removed).
        gyro: ``(N, 3)`` angular velocity in deg/s.
        ang: ``(N, 3)`` attitude angles in degrees.
        fs: Sampling rate in Hz.
        active_cfg: ``CONFIG['active']`` dictionary.
        remove_bias: Subtract the quietest-slice gyro bias.
        window_norm: Optional ``{"enabled": bool, "eps": float}`` mapping.
            When enabled, the gyro bias and the activity mask are still
            computed from the physical-unit signals (so threshold meaning and
            vote weights stay comparable), then ``a_lin`` and ``gyro`` are
            z-scored per channel over the window and the derived signals
            (magnitudes, derivatives, principal axis) are rebuilt from them.

    Returns:
        Dict with linear acceleration, gyro, relative angles, magnitudes,
        derivatives, principal-axis projection, masks and segments.

    Example:
        sig = build_signals(a_lin, gyro, ang, 200.0, cfg['active'])
    """
    a_lin = np.asarray(a_lin, float).copy()
    gyro = np.asarray(gyro, float).copy()
    ang = np.asarray(ang, float).copy()
    n = len(a_lin)
    valid = np.ones(n, dtype=bool)

    if remove_bias:
        bias = estimate_gyro_bias(gyro, fs, 0.15)
        # A bias is a small constant offset. If the quietest slice of an
        # all-motion window still averages tens of deg/s, that is real motion,
        # not bias, so subtracting it would corrupt the gyro channels.
        if float(np.linalg.norm(bias)) > 30.0:
            bias = np.zeros(3)
        gyro = gyro - bias

    ang = unwrap_angles(ang)
    ang_rel = ang - ang[0]
    acc_mag = np.linalg.norm(a_lin, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    ref_a = float(np.percentile(acc_mag[valid], 95)) if valid.any() else 0.0
    ref_w = float(np.percentile(gyro_mag[valid], 95)) if valid.any() else 0.0
    thr_a = max(active_cfg["acc_thr_g"], active_cfg["rel_frac"] * ref_a)
    thr_w = max(active_cfg["gyro_thr_dps"], active_cfg["rel_frac"] * ref_w)
    motion = ((acc_mag > thr_a) | (gyro_mag > thr_w)) & valid
    if active_cfg["close_sec"] > 0:
        k = max(1, int(round(active_cfg["close_sec"] * fs)))
        motion = ndimage.binary_closing(
            motion, structure=np.ones(k, bool), border_value=0
        )
    active = motion & valid
    if active.sum() < active_cfg["min_samples"]:
        active = valid.copy()
    segs = mask_segments(active)

    valid_segs = mask_segments(valid)
    jerk = masked_derivative(a_lin, valid_segs, fs)
    gyro_rate = masked_derivative(gyro, valid_segs, fs)
    jerk[~active] = 0.0
    gyro_rate[~active] = 0.0

    axis_dir, axis_ratio = principal_axis(a_lin, active)
    p = a_lin @ axis_dir

    # Per-window z-score of the 6-axis window: the activity mask above was
    # already derived from physical units, so only the signals that feed the
    # model change scale here.
    if window_norm and window_norm.get("enabled", False):
        eps = float(window_norm.get("eps", 1e-6))
        a_lin = zscore_window_columns(a_lin, eps)
        gyro = zscore_window_columns(gyro, eps)
        acc_mag = np.linalg.norm(a_lin, axis=1)
        gyro_mag = np.linalg.norm(gyro, axis=1)
        jerk = masked_derivative(a_lin, valid_segs, fs)
        gyro_rate = masked_derivative(gyro, valid_segs, fs)
        jerk[~active] = 0.0
        gyro_rate[~active] = 0.0
        axis_dir, axis_ratio = principal_axis(a_lin, active)
        p = a_lin @ axis_dir

    return {
        "a_lin": a_lin,
        "gyro": gyro,
        "ang_rel": ang_rel,
        "acc_mag": acc_mag,
        "gyro_mag": gyro_mag,
        "jerk": jerk,
        "jerk_mag": np.linalg.norm(jerk, axis=1),
        "gyro_rate": gyro_rate,
        "gyro_rate_mag": np.linalg.norm(gyro_rate, axis=1),
        "p": p,
        "axis_dir": axis_dir,
        "axis_ratio": axis_ratio,
        "active": active,
        "valid": valid,
        "segs": segs,
        "mode": "stretch",
        "head": 0,
        "tail": 0,
    }


# ---------------------------------------------------------------------------
# Global single-value statistics
# ---------------------------------------------------------------------------
def segment_stats(x, segs, dt, signed=True):
    """Mean..max|dx| statistics of one signal over the active segments.

    Parameters:
        x: 1-D signal.
        segs: Contiguous active segments.
        dt: Sample spacing in seconds.
        signed: Keep the signed AUC (magnitudes pass ``False``).

    Returns:
        Ordered dict of scalars.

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
        warnings.simplefilter("ignore")
        skew = float(stats.skew(vals))
        kurt = float(stats.kurtosis(vals))
    out = {
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "range": float(np.ptp(vals)),
        "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
        "skew": skew,
        "kurt": kurt,
        "rms": float(np.sqrt(np.mean(vals**2))),
        "absauc": float(np.sum(np.abs(vals)) * dt),
        "absmax": float(np.max(np.abs(vals))),
        "drms": float(np.sqrt(np.mean(diffs**2))),
        "dmad": float(np.mean(np.abs(diffs))),
        "dmax": float(np.max(np.abs(diffs))),
    }
    if signed:
        out["auc"] = float(np.sum(vals) * dt)
    return out


def spectral_features(x, fs, cfg):
    """Spectral summary of one contiguous signal (one value per feature).

    Parameters:
        x: 1-D signal with at least ~32 samples.
        fs: Sampling rate in Hz.
        cfg: ``CONFIG['spectral']`` dictionary.

    Returns:
        Dict with dominant frequency, centroid, bandwidth, rolloff, flatness,
        entropy, spectral flux and band energy ratios.

    Example:
        spectral_features(seg, 200.0, cfg['spectral'])
    """
    keys = (
        [
            "domfreq",
            "centroid",
            "bandwidth",
            "rolloff",
            "flatness",
            "entropy",
            "flux_mean",
            "flux_max",
            "flux_std",
        ]
        + [f"band{k + 1}" for k in range(len(cfg["bands"]))]
    )
    if len(x) < 32:
        return {k: 0.0 for k in keys}

    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(n))) ** 2
    freq = np.fft.rfftfreq(n, 1.0 / fs)
    band = (freq >= cfg["fmin"]) & (freq <= cfg["fmax"])
    if not band.any() or spec[band].sum() <= 0:
        return {k: 0.0 for k in keys}

    f, p = freq[band], spec[band]
    total = p.sum()
    centroid = float((f * p).sum() / total)
    bandwidth = float(np.sqrt(((f - centroid) ** 2 * p).sum() / total))
    cum = np.cumsum(p) / total
    rolloff = float(f[min(np.searchsorted(cum, cfg["rolloff"]), len(f) - 1)])
    eps = 1e-12
    flatness = float(np.exp(np.mean(np.log(p + eps))) / (p.mean() + eps))
    prob = p / total
    entropy = float(-(prob * np.log(prob + eps)).sum() / np.log(len(prob)))

    frame, hop = int(cfg["frame"]), int(cfg["hop"])
    mags = (
        [
            np.abs(np.fft.rfft(x[s : s + frame] * np.hanning(frame)))
            for s in range(0, n - frame + 1, hop)
        ]
        if n >= frame + hop
        else []
    )
    if len(mags) >= 2:
        d = np.linalg.norm(np.diff(np.vstack(mags), axis=0), axis=1)
        flux_mean, flux_max, flux_std = (
            float(d.mean()),
            float(d.max()),
            float(d.std()),
        )
    else:
        flux_mean = flux_max = flux_std = 0.0

    out = {
        "domfreq": float(f[int(np.argmax(p))]),
        "centroid": centroid,
        "bandwidth": bandwidth,
        "rolloff": rolloff,
        "flatness": flatness,
        "entropy": entropy,
        "flux_mean": flux_mean,
        "flux_max": flux_max,
        "flux_std": flux_std,
    }
    for k, (lo, hi) in enumerate(cfg["bands"], start=1):
        sel = (freq >= lo) & (freq < hi)
        out[f"band{k}"] = float(spec[sel].sum() / total)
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
        _safe_level(400, 'db4', 4)      # 4
    """
    wavelet = pywt.Wavelet(name)
    return int(max(0, min(requested, pywt.dwt_max_level(n, wavelet.dec_len))))


def wavelet_features(x, cfg):
    """Wavelet-packet sub-band energy ratios and coefficient statistics.

    Parameters:
        x: 1-D signal.
        cfg: ``CONFIG['wavelet']`` dictionary.

    Returns:
        Dict with ``wpack_k`` ratios and ``wcoef_L{level}_*`` scalars.

    Example:
        wavelet_features(seg, cfg['wavelet'])
    """
    n = len(x)
    name = cfg["name"]
    level = int(cfg["packet_level"])
    self_ok = _safe_level(n, name, level) >= level

    e = np.zeros(2**level)
    if self_ok:
        wp = pywt.WaveletPacket(
            data=np.asarray(x, float), wavelet=name, mode="symmetric", maxlevel=level
        )
        nodes = wp.get_level(level, order="freq")
        e = np.array([float(np.sum(node.data**2)) for node in nodes])
        if e.sum() > 0:
            e = e / e.sum()
    out = {f"wpack_{k}": float(v) for k, v in enumerate(e)}

    cl = int(cfg["coef_level"])
    for lvl in range(1, cl + 1):
        out[f"wcoef_L{lvl}_meanabs"] = 0.0
        out[f"wcoef_L{lvl}_std"] = 0.0
    if _safe_level(n, name, cl) >= cl:
        coeffs = pywt.wavedec(np.asarray(x, float), name, level=cl)
        for j, c in enumerate(coeffs[1:], start=1):
            lvl = cl - j + 1
            out[f"wcoef_L{lvl}_meanabs"] = float(np.mean(np.abs(c)))
            out[f"wcoef_L{lvl}_std"] = float(np.std(c))
    return out


def autocorr_features(x, fs, cfg):
    """Largest normalised autocorrelation and its lag.

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cfg: ``CONFIG['autocorr']`` dictionary.

    Returns:
        ``{'ac_max': value, 'ac_lag': seconds}``.

    Example:
        autocorr_features(seg, 200.0, cfg['autocorr'])
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    if n < 8 or not np.any(x):
        return {"ac_max": 0.0, "ac_lag": 0.0}
    ac = np.correlate(x, x, "full")[n - 1 :]
    if ac[0] <= 0:
        return {"ac_max": 0.0, "ac_lag": 0.0}
    ac = ac / ac[0]
    lo = max(1, int(round(cfg["min_lag_sec"] * fs)))
    hi = min(n - 1, int(round(cfg["max_lag_sec"] * fs)))
    if hi <= lo:
        return {"ac_max": 0.0, "ac_lag": 0.0}
    k = int(np.argmax(ac[lo : hi + 1])) + lo
    return {"ac_max": float(ac[k]), "ac_lag": float(k / fs)}


def phase_difference(x, y, fs, fmin=0.5, fmax=25.0):
    """Cross-spectral phase between two signals at their dominant frequency.

    Parameters:
        x, y: Equal-length 1-D signals.
        fs: Sampling rate in Hz.
        fmin, fmax: Frequency range searched for the dominant peak.

    Returns:
        Phase in radians (0 when inputs are too short or flat).

    Example:
        phase_difference(a[:, 0], gyro[:, 2], 200.0)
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

    Parameters:
        x, y: Equal-length 1-D signals.

    Returns:
        Correlation coefficient or 0.

    Example:
        _pearson(np.arange(5.0), np.arange(5.0) ** 2)
    """
    xc, yc = x - x.mean(), y - y.mean()
    den = np.sqrt(np.sum(xc**2) * np.sum(yc**2))
    return float(np.sum(xc * yc) / den) if den > 0 else 0.0


def global_features(sig, fs, cfg):
    """Build every single-value global feature of one window.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: The full runtime configuration.

    Returns:
        Ordered dict of scalar features.

    Example:
        feats = global_features(sig, 200.0, cfg)
    """
    dt = 1.0 / fs
    segs = sig["segs"]
    active = sig["active"]
    valid = sig["valid"]
    a_lin, gyro = sig["a_lin"], sig["gyro"]
    ang_rel = sig["ang_rel"]

    named = {
        "lin_x": a_lin[:, 0],
        "lin_y": a_lin[:, 1],
        "lin_z": a_lin[:, 2],
        "gyro_x": gyro[:, 0],
        "gyro_y": gyro[:, 1],
        "gyro_z": gyro[:, 2],
    }
    mags = {
        "am": sig["acc_mag"],
        "wm": sig["gyro_mag"],
        "p": sig["p"],
        "jm": sig["jerk_mag"],
        "dm": sig["gyro_rate_mag"],
    }

    feats = {}
    for name, x in named.items():
        for k, v in segment_stats(x, segs, dt).items():
            feats[f"{name}_{k}"] = v
    for name, x in mags.items():
        for k, v in segment_stats(x, segs, dt, signed=(name == "p")).items():
            feats[f"{name}_{k}"] = v

    last = int(np.flatnonzero(valid)[-1]) if valid.any() else -1
    for j, ax in enumerate("xyz"):
        feats[f"angle_rel_final_{ax}"] = float(ang_rel[last, j]) if last >= 0 else 0.0
    for j, ax in enumerate("xyz"):
        d = (
            np.concatenate([np.diff(ang_rel[a:b, j]) for a, b in segs])
            if segs
            else np.array([0.0])
        )
        feats[f"angle_abs_cum_{ax}"] = float(np.abs(d).sum())
    rot_dir, _rot_ratio = principal_axis(gyro, active)
    w_proj = gyro @ rot_dir
    feats["rot_total_deg"] = float(np.abs(w_proj[active]).sum() * dt)
    feats["rot_signed_deg"] = float(w_proj[active].sum() * dt)

    feats["active_duration_s"] = float(active.sum() * dt)
    feats["axis_energy_ratio"] = float(sig["axis_ratio"])
    for tag, arr in (("jerk", sig["jerk_mag"]), ("angrate", sig["gyro_rate_mag"])):
        feats[f"{tag}_peak"] = float(np.max(arr[active])) if active.any() else 0.0
        feats[f"{tag}_rms"] = (
            float(np.sqrt(np.mean(arr[active] ** 2))) if active.any() else 0.0
        )

    a_seg = np.concatenate([a_lin[a:b] for a, b in segs]) if segs else a_lin
    g_seg = np.concatenate([gyro[a:b] for a, b in segs]) if segs else gyro
    s, e = longest_segment(segs)
    for i, ax in enumerate("xyz"):
        for j, gx in enumerate("xyz"):
            feats[f"corr_lin{ax}_gyro{gx}"] = _pearson(a_seg[:, i], g_seg[:, j])
            feats[f"phase_lin{ax}_gyro{gx}"] = phase_difference(
                a_lin[s:e, i],
                gyro[s:e, j],
                fs,
                cfg["spectral"]["fmin"],
                cfg["spectral"]["fmax"],
            )

    for name, x in mags.items():
        for k, v in autocorr_features(x[s:e], fs, cfg["autocorr"]).items():
            feats[f"{name}_{k}"] = v

    if cfg["extract"]["spectral"]:
        for name, x in mags.items():
            for k, v in spectral_features(x[s:e], fs, cfg["spectral"]).items():
                feats[f"{name}_{k}"] = v

    if cfg["extract"]["wavelet"]:
        for name in ("am", "wm", "p"):
            for k, v in wavelet_features(mags[name][s:e], cfg["wavelet"]).items():
                feats[f"{name}_{k}"] = v

    if cfg["extract"]["bookkeeping"]:
        feats["win_mode"] = {"stretch": 0, "pad": 1, "truncate": 2}[sig["mode"]]
        feats["pad_head_n"] = int(sig["head"])
        feats["pad_tail_n"] = int(sig["tail"])
    return feats


# ---------------------------------------------------------------------------
# Events and stage features
# ---------------------------------------------------------------------------
def event_features(sig, fs, cfg):
    """Fixed-length event descriptors of the principal-axis projection.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: ``CONFIG['peaks']`` dictionary.

    Returns:
        Ordered dict of 23 scalars.

    Example:
        event_features(sig, 200.0, cfg['peaks'])['n_peaks']
    """
    p, valid, active = sig["p"], sig["valid"], sig["active"]
    n = len(p)
    out = {
        k: 0.0
        for k in (
            "zcr_hz",
            "n_reversals",
            "rev1_t",
            "rev2_t",
            "rev1_dir",
            "rev2_dir",
            "n_peaks",
            "pk1_t",
            "pk1_rel",
            "pk1_amp",
            "pk1_prom",
            "pk1_width",
            "pk1_rise",
            "pk1_fall",
            "pk2_exists",
            "pk2_t",
            "pk2_amp",
            "pk2_width",
            "pk_interval",
            "pos1_t",
            "neg1_t",
            "pk1_sign",
            "posneg_order",
        )
    }
    if not active.any() or not np.any(p):
        return out

    pc = np.where(valid, p, 0.0).astype(float)
    pc = pc - pc[active].mean()
    pc = ndimage.uniform_filter1d(pc, size=5, mode="nearest")
    amp = float(np.max(np.abs(pc[active])))
    if amp <= 0:
        return out

    eps = float(cfg["zc_hysteresis"]) * amp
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
    out["zcr_hz"] = len(crossings) / active_dur if active_dur > 0 else 0.0

    dist = max(1, int(round(cfg["min_dist_sec"] * fs)))
    prom = cfg["prom_frac"] * amp
    pos, prop_p = signal.find_peaks(pc, prominence=prom, distance=dist, width=0)
    neg, prop_n = signal.find_peaks(-pc, prominence=prom, distance=dist, width=0)
    turns = sorted(
        [(int(i), 1, float(prop_p["prominences"][k]), float(prop_p["widths"][k]))
         for k, i in enumerate(pos)]
        + [(int(i), -1, float(prop_n["prominences"][k]), float(prop_n["widths"][k]))
           for k, i in enumerate(neg)]
    )
    turns = [t for t in turns if valid[t[0]] and active[t[0]]]
    out["n_peaks"] = len(turns)

    if turns:
        i1, s1, pr1, w1 = turns[0]
        prev_cross = [c for c in crossings if c < i1]
        next_cross = [c for c in crossings if c > i1]
        out["pk1_t"] = i1 / fs
        out["pk1_rel"] = i1 / max(1, n - 1)
        out["pk1_amp"] = float(pc[i1])
        out["pk1_prom"] = pr1
        out["pk1_width"] = w1 / fs
        out["pk1_rise"] = (i1 - prev_cross[-1]) / fs if prev_cross else i1 / fs
        out["pk1_fall"] = (
            (next_cross[0] - i1) / fs if next_cross else (n - 1 - i1) / fs
        )
        out["pk1_sign"] = float(s1)
    if len(turns) >= 2:
        i2, _s2, _pr2, w2 = turns[1]
        out["pk2_exists"] = 1.0
        out["pk2_t"] = i2 / fs
        out["pk2_amp"] = float(pc[i2])
        out["pk2_width"] = w2 / fs
        out["pk_interval"] = (i2 - turns[0][0]) / fs
        out["n_reversals"] = len(turns) - 1
        out["rev1_t"] = i2 / fs
        out["rev1_dir"] = float(turns[1][1])
        if len(turns) >= 3:
            out["rev2_t"] = turns[2][0] / fs
            out["rev2_dir"] = float(turns[2][1])

    pos_t = [t[0] for t in turns if t[1] > 0]
    neg_t = [t[0] for t in turns if t[1] < 0]
    if pos_t:
        out["pos1_t"] = pos_t[0] / fs
    if neg_t:
        out["neg1_t"] = neg_t[0] / fs
    if pos_t and neg_t:
        out["posneg_order"] = 1.0 if pos_t[0] < neg_t[0] else -1.0
    return out


def stage_features(sig, fs, cfg):
    """RMS, signed AUC and relative-angle increments of the four stages.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        cfg: The full runtime configuration.

    Returns:
        Ordered dict with ``n_stages`` values per signal and feature.

    Example:
        stage_features(sig, 200.0, cfg)['stage1_rms_am']
    """
    n_stages = int(cfg["n_stages"])
    n = len(sig["active"])
    edges = np.linspace(0, n, n_stages + 1).astype(int)
    dt = 1.0 / fs
    signals = {
        "am": sig["acc_mag"],
        "wm": sig["gyro_mag"],
        "p": sig["p"],
        "jm": sig["jerk_mag"],
        "dm": sig["gyro_rate_mag"],
    }
    out = {}
    prev_ang = np.zeros(3)
    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        mask = sig["valid"][a:b]
        for name, x in signals.items():
            seg = x[a:b][mask]
            out[f"stage{k + 1}_rms_{name}"] = (
                float(np.sqrt(np.mean(seg**2))) if len(seg) else 0.0
            )
            out[f"stage{k + 1}_auc_{name}"] = (
                float(np.sum(seg) * dt) if len(seg) else 0.0
            )
        idx = np.flatnonzero(mask)
        cur = sig["ang_rel"][a + idx[-1]] if len(idx) else prev_ang
        for j, ax in enumerate("xyz"):
            out[f"stage{k + 1}_dang_{ax}"] = float(cur[j] - prev_ang[j])
        prev_ang = cur

    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        seg = sig["p"][a:b][sig["valid"][a:b]]
        out[f"stage{k + 1}_p_posmax"] = float(seg.max()) if len(seg) else 0.0
        out[f"stage{k + 1}_p_negmin"] = float(seg.min()) if len(seg) else 0.0
    return out


# ---------------------------------------------------------------------------
# Runtime window entry point
# ---------------------------------------------------------------------------
def preprocess_window(acc, gyro, ang, fs, cfg):
    """Apply the offline cleaning order to one live window.

    Order (same as ``clean_imu.py``): wavelet denoise acc/gyro, then remove
    gravity with the fused attitude angles, then let :func:`build_signals`
    subtract the gyro bias and build the masks.

    Parameters:
        acc: ``(N, 3)`` raw acceleration in g.
        gyro: ``(N, 3)`` raw angular velocity in deg/s.
        ang: ``(N, 3)`` attitude angles in degrees, or all-NaN when missing.
        fs: Sampling rate in Hz.
        cfg: The runtime configuration.

    Returns:
        ``(sig, gravity_by)`` where ``gravity_by`` is ``'angle'`` or
        ``'lowpass'``.

    Example:
        sig, gravity_by = preprocess_window(acc, gyro, ang, 200.0, cfg)
    """
    acc = _fill_nans(acc)
    gyro = _fill_nans(gyro)
    ang_raw = np.asarray(ang, float)
    # A live stream without attitude frames is sent as NaNs. Keep the angle
    # path when only a few frames were dropped; those cells are interpolated.
    angle_ok = bool(np.isfinite(ang_raw).mean() >= 0.8)
    ang = _fill_nans(ang_raw)

    denoise = cfg["denoise"]
    if denoise["enabled"]:
        acc_d = np.column_stack(
            [
                wavelet_denoise(
                    acc[:, k],
                    denoise["wavelet"],
                    denoise["level"],
                    denoise["mode"],
                    denoise["threshold_scale"],
                )
                for k in range(3)
            ]
        )
        gyro_d = np.column_stack(
            [
                wavelet_denoise(
                    gyro[:, k],
                    denoise["wavelet"],
                    denoise["level"],
                    denoise["mode"],
                    denoise["threshold_scale"],
                )
                for k in range(3)
            ]
        )
    else:
        acc_d, gyro_d = acc, gyro

    if angle_ok:
        gravity_by = "angle"
        a_lin = remove_gravity(acc_d, ang, 1.0)
    else:
        gravity_by = "lowpass"
        gravity = lowpass_gravity_estimate(
            acc_d, fs, cfg["gravity"]["cutoff_hz"], cfg["gravity"]["order"]
        )
        a_lin = acc_d - gravity

    sig = build_signals(
        a_lin,
        gyro_d,
        ang,
        fs,
        cfg["active"],
        remove_bias=cfg["preprocess"]["remove_gyro_bias"],
        window_norm=cfg.get("window_norm"),
    )
    return sig, gravity_by


def extract_window_features(
    acc,
    gyro,
    ang,
    sequence_names,
    global_names,
    fs=200.0,
    cfg=None,
    gravity_by=None,
):
    """Build the model input for one 2 s live window.

    Parameters:
        acc: ``(400, 3)`` raw acceleration in g, already resampled to ``fs``.
        gyro: ``(400, 3)`` raw angular velocity in deg/s.
        ang: ``(400, 3)`` attitude angles in degrees (all-NaN if unavailable).
        sequence_names: The 22 channel names stored in the checkpoint.
        global_names: The 382 prefixed global feature names in the checkpoint.
        fs: Sampling rate in Hz.
        cfg: Runtime configuration (defaults to :func:`default_config`).
        gravity_by: Force ``'angle'`` or ``'lowpass'``; None auto-detects.

    Returns:
        ``(sequence [22, 400], globals [382], meta)`` as float32 arrays plus a
        diagnostics dict.

    Example:
        seq, glob, meta = extract_window_features(
            acc, gyro, ang, ckpt['sequence_channels'],
            ckpt['global_features'])
    """
    cfg = copy.deepcopy(cfg or DEFAULT_CONFIG)
    n_out = int(round(float(cfg["win_sec"]) * float(fs)))
    acc = np.asarray(acc, float)
    gyro = np.asarray(gyro, float)
    ang = np.asarray(ang, float)
    if acc.shape != (n_out, 3) or gyro.shape != (n_out, 3) or ang.shape != (n_out, 3):
        raise ValueError(
            f"live window shape must be ({n_out}, 3); got "
            f"{acc.shape}, {gyro.shape}, {ang.shape}"
        )

    sig, detected_gravity = preprocess_window(acc, gyro, ang, fs, cfg)
    if gravity_by is not None:
        if gravity_by == "lowpass" and detected_gravity == "angle":
            sig, detected_gravity = preprocess_window(
                acc, gyro, np.full_like(ang, np.nan), fs, cfg
            )
        elif gravity_by == "angle" and detected_gravity != "angle":
            raise ValueError("angle-based gravity removal requested without angles")

    feats = global_features(sig, fs, cfg)
    events = event_features(sig, fs, cfg["peaks"])
    stages = stage_features(sig, fs, cfg)

    seq_values = {
        "lin_acc_x": sig["a_lin"][:, 0],
        "lin_acc_y": sig["a_lin"][:, 1],
        "lin_acc_z": sig["a_lin"][:, 2],
        "gyro_x": sig["gyro"][:, 0],
        "gyro_y": sig["gyro"][:, 1],
        "gyro_z": sig["gyro"][:, 2],
        "angle_rel_x": sig["ang_rel"][:, 0],
        "angle_rel_y": sig["ang_rel"][:, 1],
        "angle_rel_z": sig["ang_rel"][:, 2],
        "lin_acc_mag": sig["acc_mag"],
        "gyro_mag": sig["gyro_mag"],
        "axis_proj": sig["p"],
        "jerk_x": sig["jerk"][:, 0],
        "jerk_y": sig["jerk"][:, 1],
        "jerk_z": sig["jerk"][:, 2],
        "jerk_mag": sig["jerk_mag"],
        "gyro_rate_x": sig["gyro_rate"][:, 0],
        "gyro_rate_y": sig["gyro_rate"][:, 1],
        "gyro_rate_z": sig["gyro_rate"][:, 2],
        "gyro_rate_mag": sig["gyro_rate_mag"],
        "active_mask": sig["active"].astype(float),
        "loss_mask": (~sig["valid"]).astype(float),
    }
    missing_seq = [n for n in sequence_names if n not in seq_values]
    if missing_seq:
        raise ValueError(f"unknown sequence channels: {missing_seq}")
    sequence = np.stack([np.asarray(seq_values[n], float) for n in sequence_names])

    lookup = {}
    for name, value in feats.items():
        lookup[f"global_scalars::{name}"] = value
    for name, value in events.items():
        lookup[f"global_events::{name}"] = value
    for name, value in stages.items():
        lookup[f"global_stage4::{name}"] = value
    missing_global = [n for n in global_names if n not in lookup]
    if missing_global:
        raise ValueError(f"unknown global features: {missing_global[:8]}")
    glob = np.asarray([lookup[n] for n in global_names], dtype=float)
    glob = np.nan_to_num(glob, nan=0.0, posinf=0.0, neginf=0.0)
    sequence = np.nan_to_num(sequence, nan=0.0, posinf=0.0, neginf=0.0)

    # Motion strength inside vs outside the valid activity interval. The
    # interval is the longest active-segment run, i.e. the stretch between the
    # start marker and the end marker that the activity mask detects. Windows
    # whose motion is dominated by the parts before the start / after the end
    # are later down-weighted by the sliding-window vote.
    seg_start, seg_stop = longest_segment(sig["segs"])
    n_samples = len(sig["acc_mag"])
    inside = np.zeros(n_samples, dtype=bool)
    inside[seg_start:seg_stop] = True
    outside = ~inside & sig["valid"]
    acc_mag = np.asarray(sig["acc_mag"], float)
    gyro_mag = np.asarray(sig["gyro_mag"], float)
    acc_ref = max(float(np.percentile(acc_mag, 95)), 1e-6)
    gyro_ref = max(float(np.percentile(gyro_mag, 95)), 1e-6)
    # Each magnitude is normalised by its own 95th percentile so acceleration
    # (g) and rotation (deg/s) contribute comparable amounts to "strength".
    inside_strength = (
        float(np.mean(acc_mag[inside])) / acc_ref
        + float(np.mean(gyro_mag[inside])) / gyro_ref
    ) if inside.any() else 0.0
    outside_strength = (
        float(np.mean(acc_mag[outside])) / acc_ref
        + float(np.mean(gyro_mag[outside])) / gyro_ref
    ) if outside.any() else 0.0
    total_strength = inside_strength + outside_strength
    outside_ratio = (
        float(outside_strength / total_strength) if total_strength > 1e-9 else 0.0
    )

    meta = {
        "gravity_by": detected_gravity,
        "active_duration_s": float(feats["active_duration_s"]),
        "axis_energy_ratio": float(feats["axis_energy_ratio"]),
        "rot_total_deg": float(feats["rot_total_deg"]),
        "acc_mag_mean": float(np.mean(sig["acc_mag"])),
        "acc_mag_peak": float(np.max(sig["acc_mag"])),
        "gyro_mag_mean": float(np.mean(sig["gyro_mag"])),
        "gyro_mag_peak": float(np.max(sig["gyro_mag"])),
        "active_ratio": float(np.mean(sig["active"])),
        # Valid activity interval (longest active run) and the motion that
        # happens outside of it; see :func:`extract_window_features` callers.
        "active_segment_start_s": round(float(seg_start) / float(fs), 3),
        "active_segment_end_s": round(float(seg_stop) / float(fs), 3),
        "active_segment_ratio": round(
            float(seg_stop - seg_start) / float(max(1, n_samples)), 4
        ),
        "inside_motion_strength": round(float(inside_strength), 4),
        "outside_motion_strength": round(float(outside_strength), 4),
        "outside_motion_ratio": round(float(outside_ratio), 4),
    }
    return sequence.astype(np.float32), glob.astype(np.float32), meta
