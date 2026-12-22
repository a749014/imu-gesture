"""Process the raw WritingRing dataset into training samples.

Implements the preprocessing of WritingRing (CHI'25) Sec. 4.4 + 5.2:

1. Ring ``*_ring_0.bin``: raw float64 rows of (acc xyz, gyro xyz, ts us).
   Timestamps advance at packet granularity (~17 ms) while rows arrive at a
   steady ~201 Hz, so frames are placed on a uniform index-based time axis.
2. Touchpad ``*_board_*.gz``: pickled Sensel frames; keep only
   (timestamp, contacts), taking the strongest contact per frame.
3. Paper 4.4: exponential smoothing ``S_t = a*X_t + (1-a)*S_{t-1}`` with
   a=0.5 on x and y inside each contact stroke; the constant IMU/touchpad
   clock offset is calibrated per sample by cross-correlating touchpad
   contact with IMU motion (align IMU peaks with touchpad presses); the
   touchpad coordinates are then linearly interpolated onto the IMU axis.
4. Paper 5.2: Madgwick attitude estimation (beta=0.041) rotates the gravity
   vector out of the accelerometer; model inputs are the gravity-free linear
   acceleration plus angular velocity.

Outputs (compatible with ``wr_data.scan_samples``)::

    {out}/user_{u}/{action}/{id}_x.npy          (T, 6) float32
    {out}/user_{u}/{action}/{id}_y.npy          (T, 2) float32, metric, per-stroke zeroed
    {out}/user_{u}/{action}/{id}_mask.npy       (T,) bool
    {out}/user_{u}/{action}/{id}_timestamp.npy  (T,) float64, microseconds
    {out}/user_{u}/{action}/{id}_board.npy      (T, 2) float32, normalised coords
    {out}/process_log.json                      per-sample stats

Usage::

    python wr_process_raw.py --raw-root D:\\data\\data --out D:\\data\\clean
"""

from __future__ import annotations

import argparse
import glob
import gzip
import importlib
import importlib.abc
import importlib.machinery
import json
import math
import os
import pickle
import sys
import time
import types

import numpy as np

SENSEL_W_M = 0.240   # Sensel Morph active area, metres
SENSEL_H_M = 0.165
SMOOTH_ALPHA = 0.5   # paper Sec. 4.4
MADGWICK_BETA = 0.041
G = 9.80665


# ---------------------------------------------------------------- ring input

def load_ring(prefix: str):
    """Read ``{prefix}_ring_0.bin`` -> (acc (N,3) m/s^2, gyr (N,3) rad/s, ts (N,) us)."""
    raw = open(prefix + "_ring_0.bin", "rb").read()
    data = np.frombuffer(raw, dtype=np.float64)
    data = data[:len(data) // 7 * 7].reshape(-1, 7)
    return (data[:, 0:3].astype(np.float64), data[:, 3:6].astype(np.float64),
            data[:, 6].astype(np.float64))


# ---------------------------------------------------------------- board input

def _stub_sensel_module():
    """The board pickles reference classes from ``core.sensel_lib``; stub them
    out so we can unpickle without the original package (we only read scalar
    attributes of the frames)."""

    class Stub:
        def __init__(self, *a, **k):
            self.__dict__.update(k)

        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {"_state": state})

    class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.startswith("core"):
                return importlib.machinery.ModuleSpec(name, self)
            return None

        def create_module(self, spec):
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            module.__getattr__ = lambda attr: Stub

    sys.meta_path.insert(0, StubFinder())


def load_board(prefix: str):
    """Concatenate all ``{prefix}_board_*.gz`` parts -> (ts (M,) us, x, y, force).

    Keeps the strongest contact of each Sensel frame; frames without contacts
    get force 0 and NaN coordinates.
    """
    parts = sorted(glob.glob(prefix + "_board_*.gz"),
                   key=lambda p: int(os.path.basename(p).split("_")[-1].split(".")[0]))
    ts_all, x_all, y_all, f_all = [], [], [], []
    for f in parts:
        with gzip.open(f, "rb") as fh:
            frames = pickle.load(fh)
        for p in frames:
            ts_all.append(p.timestamp)
            cs = p.contacts
            if cs:
                best = max(cs, key=lambda c: c.force)
                x_all.append(best.x)
                y_all.append(best.y)
                f_all.append(best.force)
            else:
                x_all.append(np.nan)
                y_all.append(np.nan)
                f_all.append(0.0)
    return (np.asarray(ts_all, np.float64), np.asarray(x_all, np.float64),
            np.asarray(y_all, np.float64), np.asarray(f_all, np.float64))


def load_words(prefix: str):
    """``{prefix}_timestamp.txt`` -> list of (start_us, word) per written item."""
    out = []
    path = prefix + "_timestamp.txt"
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                out.append((int(parts[0]), parts[1] if len(parts) > 1 else ""))
    return out


# ---------------------------------------------------------------- Madgwick

def madgwick_gravity(acc: np.ndarray, gyr: np.ndarray, dt: float,
                     beta: float = MADGWICK_BETA) -> np.ndarray:
    """Run the 6DOF Madgwick filter and return the unit gravity projection in
    the body frame for every sample (N, 3): the accelerometer reading expected
    at rest.  ``acc`` in m/s^2, ``gyr`` in rad/s, ``dt`` in seconds."""
    n = len(acc)
    out = np.empty((n, 3), np.float64)
    q0, q1, q2, q3 = 1.0, 0.0, 0.0, 0.0
    # initialise roll/pitch from the first reading (yaw = 0)
    ax, ay, az = acc[0]
    norm = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
    az = az / norm
    q0 = math.sqrt(max(0.0, 0.5 * (1.0 + az)))
    q3 = math.sqrt(max(0.0, 0.5 * (1.0 - az)))

    for i in range(n):
        gx, gy, gz = gyr[i]
        ax, ay, az = acc[i]
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if norm > 1e-9:
            ax, ay, az = ax / norm, ay / norm, az / norm
        else:
            ax = ay = 0.0
            az = 1.0
        q0q1, q1q3 = q0 * q1, q1 * q3
        q0q2, q2q3 = q0 * q2, q2 * q3
        q1q1, q2q2 = q1 * q1, q2 * q2
        # gravity (up) direction estimated by the attitude, in body frame
        g_x = 2.0 * (q1q3 - q0q2)
        g_y = 2.0 * (q0q1 + q2q3)
        g_z = 1.0 - 2.0 * (q1q1 + q2q2)
        # objective f = g(q) - measured direction, J^T f (Madgwick 2011)
        f1 = g_x - ax
        f2 = g_y - ay
        f3 = g_z - az

        step0 = -2.0 * q2 * f1 + 2.0 * q1 * f2
        step1 = 2.0 * q3 * f1 + 2.0 * q0 * f2 - 4.0 * q1 * f3
        step2 = -2.0 * q0 * f1 + 2.0 * q3 * f2 - 4.0 * q2 * f3
        step3 = 2.0 * q1 * f1 + 2.0 * q2 * f2
        norm = math.sqrt(step0 * step0 + step1 * step1 + step2 * step2
                         + step3 * step3)
        if norm > 1e-12:
            inv = beta / norm
            step0, step1, step2, step3 = step0 * inv, step1 * inv, step2 * inv, step3 * inv
        else:
            step0 = step1 = step2 = step3 = 0.0
        qdot0 = 0.5 * (-q1 * gx - q2 * gy - q3 * gz) - step0
        qdot1 = 0.5 * (q0 * gx + q2 * gz - q3 * gy) - step1
        qdot2 = 0.5 * (q0 * gy - q1 * gz + q3 * gx) - step2
        qdot3 = 0.5 * (q0 * gz + q1 * gy - q2 * gx) - step3
        q0 += qdot0 * dt
        q1 += qdot1 * dt
        q2 += qdot2 * dt
        q3 += qdot3 * dt
        norm = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        if norm > 1e-12:
            q0, q1, q2, q3 = q0 / norm, q1 / norm, q2 / norm, q3 / norm
        # gravity projection onto body frame (unit, "up" direction as the
        # accelerometer would read it at rest)
        out[i, 0] = 2.0 * (q1 * q3 - q0 * q2)
        out[i, 1] = 2.0 * (q0 * q1 + q2 * q3)
        out[i, 2] = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
    return out


# ---------------------------------------------------------------- strokes

def contact_strokes(force: np.ndarray, min_pts: int = 3):
    """Contiguous runs of ``force > 0`` -> list of (i0, i1) end-exclusive."""
    idx = np.flatnonzero(force > 0)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [len(idx) - 1]))
    return [(int(idx[s]), int(idx[e]) + 1)
            for s, e in zip(starts, ends) if idx[e] - idx[s] + 1 >= min_pts]


def exp_smooth(vals: np.ndarray, alpha: float = SMOOTH_ALPHA) -> np.ndarray:
    """Causal exponential smoothing S_t = a*X_t + (1-a)*S_{t-1} (paper 4.4)."""
    out = np.empty_like(vals)
    s = vals[0]
    for i in range(len(vals)):
        s = alpha * vals[i] + (1.0 - alpha) * s
        out[i] = s
    return out


def calibrate_offset(imu_t: np.ndarray, imu_motion: np.ndarray,
                     board_ts: np.ndarray, strokes,
                     span: float = 1.0, step: float = 0.0025):
    """Find the constant clock offset delta (s) that best aligns touchpad
    strokes with IMU motion: board time t maps to IMU time ``t - delta``
    (i.e. ``imu_t + delta = board_t``).  The score is the mean IMU motion
    energy inside the mapped strokes, so every stroke contributes equally and
    the mostly-idle contact pattern cannot dominate.  ``board_ts`` is in
    microseconds, ``imu_t`` in seconds.  Returns (delta, score, deltas grid)."""
    if not strokes:
        return 0.0, 0.0, None
    # integrate motion over the imu axis for O(1) window queries
    m = imu_motion.astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(m)))

    def window_mean(a_s: float, b_s: float) -> float:
        ia = int(np.searchsorted(imu_t, a_s, side="left"))
        ib = int(np.searchsorted(imu_t, b_s, side="left"))
        if ib <= ia:
            return np.nan
        return (csum[ib] - csum[ia]) / (ib - ia)

    deltas = np.arange(-span, span + 1e-9, step)
    scores = np.empty(len(deltas), np.float64)
    for k, d in enumerate(deltas):
        vals = []
        for (i0, i1) in strokes:
            v = window_mean(board_ts[i0] * 1e-6 - d, board_ts[i1 - 1] * 1e-6 - d)
            if not math.isnan(v):
                vals.append(v)
        scores[k] = float(np.mean(vals)) if vals else 0.0
    kbest = int(np.argmax(scores))
    return float(deltas[kbest]), float(scores[kbest]), deltas


# ---------------------------------------------------------------- pipeline

def resample_to_imu(imu_t_us: np.ndarray, board_ts_us: np.ndarray, strokes,
                    st_x, st_y, delta: float):
    """Map per-stroke smoothed coordinates (metric, stroke-zeroed) onto the IMU
    axis with clock offset ``delta`` seconds (board_t = imu_t + delta)."""
    T = len(imu_t_us)
    y_out = np.zeros((T, 2), np.float32)
    board_out = np.zeros((T, 2), np.float32)
    mask = np.zeros(T, bool)
    for (b0, b1) in strokes:
        # board stroke times on the imu clock
        t0 = board_ts_us[b0:b1] * 1e-6 - delta
        t1 = t0[-1]
        lo = np.searchsorted(imu_t_us, t0[0] * 1e6, side="left")
        hi = np.searchsorted(imu_t_us, t1 * 1e6, side="right")
        if hi <= lo:
            continue
        seg_t = imu_t_us[lo:hi] * 1e-6
        # np.interp needs ascending x; board ts are ascending
        sx = np.interp(seg_t, t0, st_x[b0:b1])
        sy = np.interp(seg_t, t0, st_y[b0:b1])
        x_m = sx * SENSEL_W_M
        y_m = (1.0 - sy) * SENSEL_H_M
        x0, y0 = x_m[0], y_m[0]
        y_out[lo:hi, 0] = x_m - x0
        y_out[lo:hi, 1] = y_m - y0
        board_out[lo:hi, 0] = sx
        board_out[lo:hi, 1] = sy
        mask[lo:hi] = True
    return y_out, board_out, mask


def truth_velocity_on_imu(imu_t_us: np.ndarray, board_ts_us: np.ndarray,
                          strokes, st_x, st_y, delta: float):
    """Interpolate smoothed board coordinates onto the IMU axis with clock
    offset ``delta`` and return the per-frame truth velocity (m/s) plus its
    contact mask.  Velocities use central differences over IMU frames."""
    rate = 1.0 / np.median(np.diff(imu_t_us)) * 1e6
    T = len(imu_t_us)
    xy = np.zeros((T, 2))
    mask = np.zeros(T, bool)
    bt = board_ts_us * 1e-6 - delta
    for (i0, i1) in strokes:
        t0 = bt[i0:i1]
        lo = int(np.searchsorted(imu_t_us, t0[0] * 1e6, side="left"))
        hi = int(np.searchsorted(imu_t_us, t0[-1] * 1e6, side="right"))
        if hi - lo < 3:
            continue
        seg_t = imu_t_us[lo:hi] * 1e-6
        xy[lo:hi, 0] = np.interp(seg_t, t0, st_x[i0:i1]) * SENSEL_W_M
        xy[lo:hi, 1] = (1.0 - np.interp(seg_t, t0, st_y[i0:i1])) * SENSEL_H_M
        mask[lo:hi] = True
    vel = np.zeros_like(xy)
    if T >= 3:
        vel[1:-1] = (xy[2:] - xy[:-2]) * rate / 2.0
    mask &= np.concatenate(([False], mask[1:-1], [False]))
    return vel, mask


def refine_offset(imu_t_us: np.ndarray, feats: np.ndarray,
                  board_ts_us: np.ndarray, strokes, st_x, st_y, d0: float,
                  span: float = 0.25, step: float = 0.0025):
    """Frame-level refinement of the clock offset around the coarse estimate
    ``d0``.  For every candidate delta the truth velocity is recomputed and
    correlated against all IMU channels; the score is the sum of absolute
    correlations over contact frames (mask taken from the candidate itself so
    candidates are comparable).  Returns (delta, score)."""
    best_d, best_s = d0, -1.0
    for d in np.arange(d0 - span, d0 + span + 1e-9, step):
        vel, m = truth_velocity_on_imu(imu_t_us, board_ts_us, strokes,
                                       st_x, st_y, d)
        if m.sum() < 500:
            continue
        vx, vy = vel[m, 0], vel[m, 1]
        score = 0.0
        for c in range(feats.shape[1]):
            a = feats[m, c]
            a = (a - a.mean()) / (a.std() + 1e-9)
            for v in (vx, vy):
                s = v.std()
                if s < 1e-9:
                    continue
                score += abs(float(np.dot(a, (v - v.mean()) / s)) / len(a))
        if score > best_s:
            best_s, best_d = score, float(d)
    return best_d, best_s


def process_sample(prefix: str, out_dir: str) -> dict:
    """Process one raw sample directory entry ``{prefix}`` (no extension)."""
    t0 = time.time()
    acc, gyr, rts = load_ring(prefix)
    N = len(rts)
    if N < 200:
        raise ValueError(f"ring too short: {N} rows")
    span_s = (rts[-1] - rts[0]) * 1e-6
    if span_s <= 0:
        raise ValueError("ring span <= 0")
    rate = (N - 1) / span_s                      # effective row rate (Hz)
    imu_t_us = rts[0] + np.arange(N) / rate * 1e6

    bts, bx, by, bf = load_board(prefix)
    if len(bts) == 0:
        raise ValueError("touchpad data empty")
    if not np.all(np.diff(bts) >= 0):
        # some recordings have millisecond jitter; sort frames stably
        order = np.argsort(bts, kind="stable")
        bts, bx, by, bf = bts[order], bx[order], by[order], bf[order]

    # strokes on the board stream, smoothed inside each stroke (paper 4.4)
    strokes = contact_strokes(bf)
    if not strokes:
        raise ValueError("no contact strokes on the touchpad")
    st_x = bx.copy()
    st_y = by.copy()
    for (i0, i1) in strokes:
        st_x[i0:i1] = exp_smooth(bx[i0:i1])
        st_y[i0:i1] = exp_smooth(by[i0:i1])

    # Madgwick attitude -> remove gravity from the accelerometer (paper 5.2)
    g_proj = madgwick_gravity(acc, gyr, 1.0 / rate)
    lin_acc = (acc - g_proj * G).astype(np.float32)
    x_out = np.concatenate([lin_acc, gyr.astype(np.float32)], axis=1)

    # clock offset: coarse stroke-energy alignment, then frame-level
    # correlation refinement against the gravity-free IMU channels
    gnorm = np.linalg.norm(gyr, axis=1)
    motion = np.clip(gnorm - np.percentile(gnorm, 5), 0.0, None)
    d_coarse, coarse_score, _ = calibrate_offset(imu_t_us * 1e-6, motion,
                                                 bts, strokes)
    feats = (x_out - x_out.mean(axis=0)) / (x_out.std(axis=0) + 1e-9)
    delta, refine_score = refine_offset(imu_t_us, feats, bts, strokes,
                                        st_x, st_y, d_coarse)

    y_out, board_out, mask = resample_to_imu(imu_t_us, bts, strokes, st_x,
                                             st_y, delta)

    os.makedirs(out_dir, exist_ok=True)
    np.save(out_dir + "_x.npy", x_out)
    np.save(out_dir + "_y.npy", y_out)
    np.save(out_dir + "_mask.npy", mask)
    np.save(out_dir + "_timestamp.npy", imu_t_us)
    np.save(out_dir + "_board.npy", board_out)
    return {
        "prefix": prefix, "frames": int(N), "rate_hz": round(rate, 3),
        "board_points": int(len(bts)), "strokes": len(strokes),
        "delta_s": round(delta, 4), "delta_coarse_s": round(d_coarse, 4),
        "align_score": round(refine_score, 4), "coarse_score": round(coarse_score, 4),
        "mask_frac": round(float(mask.mean()), 3),
        "words": len(load_words(prefix)),
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-root", default=r"D:\data\data")
    ap.add_argument("--out", default=r"D:\data\clean")
    ap.add_argument("--limit", type=int, default=0, help="process first N samples")
    ap.add_argument("--users", default="", help="comma list like user_1,user_2")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    _stub_sensel_module()
    users = sorted((d for d in os.listdir(args.raw_root) if d.startswith("user_")),
                   key=lambda s: int(s.split("_")[-1]))
    if args.users:
        want = set(args.users.split(","))
        users = [u for u in users if u in want]
    log = []
    n_ok = 0
    for u in users:
        udir = os.path.join(args.raw_root, u)
        for a in sorted(os.listdir(udir), key=int):
            adir = os.path.join(udir, a)
            prefices = sorted(
                {os.path.join(adir, f.split("_board_")[0].split("_ring_")[0]
                              .split("_timestamp.txt")[0])
                 for f in os.listdir(adir)
                 if f.endswith((".bin", ".gz")) and not f.endswith("_ring_1.bin")},
                key=lambda p: int(os.path.basename(p).split("_")[-1]))
            for prefix in prefices:
                if os.path.exists(prefix + "_x.npy") and os.path.exists(prefix + "_mask.npy"):
                    print("skip (exists):", prefix, flush=True)
                    n_ok += 1
                    continue
                try:
                    info = process_sample(prefix, prefix.replace(args.raw_root, args.out))
                    log.append(info)
                    n_ok += 1
                    print(f"[{n_ok}] {u}/{a}/{os.path.basename(prefix)} "
                          f"frames={info['frames']} strokes={info['strokes']} "
                          f"delta={info['delta_s']}s score={info['align_score']} "
                          f"mask={info['mask_frac']} ({info['seconds']}s)", flush=True)
                except Exception as exc:
                    log.append({"prefix": prefix, "error": repr(exc)})
                    print(f"[skip] {prefix}: {exc!r}", flush=True)
                if args.limit and n_ok >= args.limit:
                    break
            if args.limit and n_ok >= args.limit:
                break
        if args.limit and n_ok >= args.limit:
            break
    with open(os.path.join(args.out, "process_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    print(f"done: {n_ok} samples ok, {sum(1 for e in log if 'error' in e)} skipped",
          flush=True)


if __name__ == "__main__":
    main()