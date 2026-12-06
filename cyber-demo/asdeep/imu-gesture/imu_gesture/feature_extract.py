"""Global feature extraction for the late-fusion gesture model.

This module ports the subset of the original ``sliding_window_features.py``
that the fusion model uses:

* global statistics / angle / intensity features (153 scalars);
* four-stage RMS/AUC/angle-delta features (60 scalars).

The functions operate on an already resampled ``(400, 3)`` window, so the same
code can be used both for the offline ``features/*.csv`` tables and for
augmented training windows.  Spectral, wavelet, event, autocorrelation and
correlation/phase blocks are intentionally omitted.

Units follow the feature tables:

* linear acceleration: ``g``
* angular velocity: ``deg/s``
* relative angle: ``deg``
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import ndimage, stats

FS = 200.0
WINDOW = 400

ACTIVE_CFG = {
    "acc_thr_g": 0.02,
    "gyro_thr_dps": 3.0,
    "rel_frac": 0.15,
    "close_sec": 0.05,
    "min_samples": 8,
}


def mask_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the contiguous ``True`` runs of a boolean mask.

    Parameters:
        mask: One-dimensional boolean array.

    Returns:
        List of ``(start, stop)`` half-open index pairs.

    Example:
        mask_segments(np.array([0, 1, 1, 0, 1], bool))  # [(1, 3), (4, 5)]
    """
    m = np.asarray(mask, dtype=bool)
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops)]


def longest_segment(segs: list[tuple[int, int]]) -> tuple[int, int]:
    """Return the longest ``(start, stop)`` pair, or ``(0, 0)`` when empty.

    Example:
        longest_segment([(0, 10), (20, 45)])  # (20, 45)
    """
    return max(segs, key=lambda ab: ab[1] - ab[0]) if segs else (0, 0)


def masked_derivative(x: np.ndarray, segs: list[tuple[int, int]], fs: float) -> np.ndarray:
    """Per-sample derivative inside each segment, zero everywhere else.

    Parameters:
        x: ``(N,)`` or ``(N, C)`` signal.
        segs: Contiguous segments from :func:`mask_segments`.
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


def principal_axis(v: np.ndarray, active: np.ndarray) -> tuple[np.ndarray, float]:
    """First principal component of a 3-axis signal and its energy share.

    Parameters:
        v: ``(N, 3)`` samples.
        active: Boolean mask restricting the PCA to the motion segment.

    Returns:
        ``(direction, ratio)`` where ``direction`` is a unit vector with the
        largest active excursion positive and ``ratio = lambda_1 / sum(lambda)``.

    Example:
        direction, ratio = principal_axis(a_lin, active)
        projection = a_lin @ direction
    """
    sel = v[active] if active.sum() >= 3 else v
    if len(sel) < 3:
        return np.array([1.0, 0.0, 0.0]), 0.0
    cov = np.cov(sel - sel.mean(axis=0), rowvar=False)
    w, vec = np.linalg.eigh(np.atleast_2d(cov))
    direction = vec[:, int(np.argmax(w))]
    proj = v @ direction
    ref = proj[active] if active.sum() >= 3 else proj
    if len(ref):
        peak = int(np.argmax(np.abs(ref)))
        if ref[peak] < 0:
            direction = -direction
    total = float(np.sum(w))
    return direction, float(np.max(w) / total) if total > 0 else 0.0


def build_signals(
    acc: np.ndarray,
    gyro: np.ndarray,
    ang_rel: np.ndarray,
    valid: np.ndarray,
    fs: float = FS,
    active_cfg: dict | None = None,
) -> dict:
    """Derive all signals and masks needed by the global feature blocks.

    Parameters:
        acc: ``(N, 3)`` linear acceleration in ``g``.
        gyro: ``(N, 3)`` angular velocity in ``deg/s`` (bias already removed).
        ang_rel: ``(N, 3)`` relative angle in ``deg``.
        valid: ``(N,)`` boolean mask; ``False`` marks zero-padded samples.
        fs: Sampling rate in Hz.
        active_cfg: Threshold dictionary; defaults to :data:`ACTIVE_CFG`.

    Returns:
        Dictionary with linear acceleration, gyro, relative angle, magnitudes,
        jerk, angular rate, principal-axis projection, masks and segments.

    Example:
        sig = build_signals(acc, gyro, ang, valid)
        sig["p"].shape  # (400,)
    """
    cfg = dict(ACTIVE_CFG if active_cfg is None else active_cfg)
    acc = np.asarray(acc, dtype=float)
    gyro = np.asarray(gyro, dtype=float)
    ang_rel = np.asarray(ang_rel, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if acc.shape != gyro.shape or acc.shape != ang_rel.shape or len(valid) != len(acc):
        raise ValueError("acc/gyro/ang_rel must share shape (N, 3) and valid must be (N,)")

    a_lin = acc.copy()
    w = gyro.copy()
    ang = ang_rel.copy()
    a_lin[~valid] = 0.0
    w[~valid] = 0.0
    ang[~valid] = 0.0

    acc_mag = np.linalg.norm(a_lin, axis=1)
    gyro_mag = np.linalg.norm(w, axis=1)

    ref_a = float(np.percentile(acc_mag[valid], 95)) if valid.any() else 0.0
    ref_w = float(np.percentile(gyro_mag[valid], 95)) if valid.any() else 0.0
    thr_a = max(float(cfg["acc_thr_g"]), float(cfg["rel_frac"]) * ref_a)
    thr_w = max(float(cfg["gyro_thr_dps"]), float(cfg["rel_frac"]) * ref_w)

    motion = ((acc_mag > thr_a) | (gyro_mag > thr_w)) & valid
    if float(cfg["close_sec"]) > 0:
        k = max(1, int(round(float(cfg["close_sec"]) * fs)))
        motion = ndimage.binary_closing(
            motion, structure=np.ones(k, dtype=bool), border_value=0
        )
    active = motion & valid
    if int(active.sum()) < int(cfg["min_samples"]):
        active = valid.copy()

    segs = mask_segments(active)
    valid_segs = mask_segments(valid)
    jerk = masked_derivative(a_lin, valid_segs, fs)
    gyro_rate = masked_derivative(w, valid_segs, fs)
    jerk[~active] = 0.0
    gyro_rate[~active] = 0.0

    axis_dir, axis_ratio = principal_axis(a_lin, active)
    projection = a_lin @ axis_dir

    return {
        "a_lin": a_lin,
        "gyro": w,
        "ang_rel": ang,
        "acc_mag": acc_mag,
        "gyro_mag": gyro_mag,
        "jerk": jerk,
        "jerk_mag": np.linalg.norm(jerk, axis=1),
        "gyro_rate": gyro_rate,
        "gyro_rate_mag": np.linalg.norm(gyro_rate, axis=1),
        "p": projection,
        "axis_dir": axis_dir,
        "axis_ratio": axis_ratio,
        "active": active,
        "valid": valid,
        "segs": segs,
    }


def segment_stats(x: np.ndarray, segs: list[tuple[int, int]], dt: float, signed: bool = True) -> dict:
    """Statistics of one signal over the active segments.

    Parameters:
        x: One-dimensional signal.
        segs: Contiguous active segments.
        dt: Sample spacing in seconds.
        signed: Keep the signed AUC; magnitudes pass ``False``.

    Returns:
        Ordered dictionary with mean/std/range/iqr/skew/kurt/rms/absauc/absmax/
        drms/dmad/dmax and optionally ``auc``.

    Example:
        segment_stats(sig["acc_mag"], sig["segs"], 0.005)["rms"]
    """
    if segs:
        vals = np.concatenate([x[a:b] for a, b in segs])
        diffs = np.concatenate([np.diff(x[a:b]) for a, b in segs])
    else:
        vals = np.array([0.0])
        diffs = np.array([0.0])
    if vals.size == 0:
        vals = np.array([0.0])
    if diffs.size == 0:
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
        "rms": float(np.sqrt(np.mean(vals ** 2))),
        "absauc": float(np.sum(np.abs(vals)) * dt),
        "absmax": float(np.max(np.abs(vals))),
        "drms": float(np.sqrt(np.mean(diffs ** 2))),
        "dmad": float(np.mean(np.abs(diffs))),
        "dmax": float(np.max(np.abs(diffs))),
    }
    if signed:
        out["auc"] = float(np.sum(vals) * dt)
    return out


def stats_angle_intensity_features(sig: dict, fs: float = FS) -> dict:
    """Build the 153 statistics / angle / intensity global features.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.

    Returns:
        Ordered dictionary with the same names and order as the corresponding
        columns of ``global_scalars.csv``.

    Example:
        feats = stats_angle_intensity_features(sig)
        feats["gyro_z_rms"]
    """
    dt = 1.0 / fs
    segs = sig["segs"]
    active = sig["active"]
    valid = sig["valid"]
    a_lin, gyro, ang_rel = sig["a_lin"], sig["gyro"], sig["ang_rel"]

    named = {
        "lin_x": a_lin[:, 0],
        "lin_y": a_lin[:, 1],
        "lin_z": a_lin[:, 2],
        "gyro_x": gyro[:, 0],
        "gyro_y": gyro[:, 1],
        "gyro_z": gyro[:, 2],
    }
    magnitudes = {
        "am": sig["acc_mag"],
        "wm": sig["gyro_mag"],
        "p": sig["p"],
        "jm": sig["jerk_mag"],
        "dm": sig["gyro_rate_mag"],
    }

    feats: dict[str, float] = {}
    for name, values in named.items():
        for key, value in segment_stats(values, segs, dt).items():
            feats[f"{name}_{key}"] = value
    for name, values in magnitudes.items():
        for key, value in segment_stats(values, segs, dt, signed=(name == "p")).items():
            feats[f"{name}_{key}"] = value

    last = int(np.flatnonzero(valid)[-1]) if valid.any() else -1
    for j, axis in enumerate("xyz"):
        feats[f"angle_rel_final_{axis}"] = float(ang_rel[last, j]) if last >= 0 else 0.0
    for j, axis in enumerate("xyz"):
        diffs = (
            np.concatenate([np.diff(ang_rel[a:b, j]) for a, b in segs])
            if segs
            else np.array([0.0])
        )
        feats[f"angle_abs_cum_{axis}"] = float(np.abs(diffs).sum()) if diffs.size else 0.0

    rot_dir, _ = principal_axis(gyro, active)
    w_proj = gyro @ rot_dir
    feats["rot_total_deg"] = (
        float(np.abs(w_proj[active]).sum() * dt) if active.any() else 0.0
    )
    feats["rot_signed_deg"] = (
        float(w_proj[active].sum() * dt) if active.any() else 0.0
    )

    feats["active_duration_s"] = float(active.sum() * dt)
    feats["axis_energy_ratio"] = float(sig["axis_ratio"])
    for tag, values in (("jerk", sig["jerk_mag"]), ("angrate", sig["gyro_rate_mag"])):
        feats[f"{tag}_peak"] = float(np.max(values[active])) if active.any() else 0.0
        feats[f"{tag}_rms"] = (
            float(np.sqrt(np.mean(values[active] ** 2))) if active.any() else 0.0
        )
    return feats


def stage_features(sig: dict, fs: float = FS, n_stages: int = 4) -> dict:
    """Build the 60 four-stage RMS/AUC/angle-delta global features.

    Parameters:
        sig: Output of :func:`build_signals`.
        fs: Sampling rate in Hz.
        n_stages: Number of equal stages (the training tables use four).

    Returns:
        Ordered dictionary with the same names and order as
        ``global_stage4.csv``.

    Example:
        feats = stage_features(sig)
        feats["stage2_rms_am"]
    """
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
    out: dict[str, float] = {}
    prev_ang = np.zeros(3)
    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        mask = sig["valid"][a:b]
        for name, values in signals.items():
            seg = values[a:b][mask]
            out[f"stage{k + 1}_rms_{name}"] = (
                float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0
            )
            out[f"stage{k + 1}_auc_{name}"] = (
                float(np.sum(seg) * dt) if len(seg) else 0.0
            )
        idx = np.flatnonzero(mask)
        cur = sig["ang_rel"][a + idx[-1]] if len(idx) else prev_ang
        for j, axis in enumerate("xyz"):
            out[f"stage{k + 1}_dang_{axis}"] = float(cur[j] - prev_ang[j])
        prev_ang = cur

    for k in range(n_stages):
        a, b = edges[k], edges[k + 1]
        seg = sig["p"][a:b][sig["valid"][a:b]]
        out[f"stage{k + 1}_p_posmax"] = float(seg.max()) if len(seg) else 0.0
        out[f"stage{k + 1}_p_negmin"] = float(seg.min()) if len(seg) else 0.0
    return out


def extract_global_features(
    acc: np.ndarray,
    gyro: np.ndarray,
    ang_rel: np.ndarray,
    valid: np.ndarray,
    fs: float = FS,
    active_cfg: dict | None = None,
) -> dict:
    """Extract the 213 global features used by the fusion model.

    Parameters:
        acc: ``(N, 3)`` linear acceleration in ``g``.
        gyro: ``(N, 3)`` angular velocity in ``deg/s``.
        ang_rel: ``(N, 3)`` relative angle in ``deg``.
        valid: ``(N,)`` boolean validity mask.
        fs: Sampling rate in Hz.
        active_cfg: Optional active-motion thresholds.

    Returns:
        Dictionary with 153 statistics/angle/intensity keys followed by 60
        stage keys.

    Example:
        feats = extract_global_features(acc, gyro, ang, valid)
        len(feats)  # 213
    """
    sig = build_signals(acc, gyro, ang_rel, valid, fs, active_cfg)
    feats = stats_angle_intensity_features(sig, fs)
    feats.update(stage_features(sig, fs))
    return feats
