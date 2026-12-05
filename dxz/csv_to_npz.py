"""
csv_to_npz.py -- convert a blank-line grouped WT901 recording into the
                section-5 model input format ([11, 400] sequence windows).

The raw CSV exported by the acquisition app stores one complete gesture per
blank-line separated block.  This script rebuilds, for every block, the eleven
channels the MoE classifier expects:

    0-2   lin_acc_x/y/z    g        gravity-free linear acceleration
    3-5   gyro_x/y/z       deg/s    bias-corrected angular velocity
    6     lin_acc_mag      g
    7     gyro_mag         deg/s
    8     axis_proj        g        principal-axis projection
    9     jerk_mag         g/s
    10    gyro_rate_mag    deg/s^2

The processing order mirrors the upstream training pipeline
(`data_wash/imu_pipeline/clean_imu.py` + `sliding_window_features.py`):

    1. read one blank-line group (one gesture) and sort by ProgramRuntime;
    2. wavelet soft-threshold denoise on Acc + Gyro (db4, 4 levels);
    3. remove gyro bias estimated from the quietest 0.15 s of the group;
    4. subtract the gravity projection computed from AngleX/Y/Z;
    5. stretch the group onto the fixed 2 s @ 200 Hz grid by *row index*
       (ProgramRuntime is a BLE packet-arrival stamp, not a sample clock);
    6. derive magnitudes, PCA projection, jerk and angular acceleration;
    7. save one `.npz` per window with `seq` shaped [11, 400].

Use
---
    conda run -n guanganzhiyi python csv_to_npz.py --csv test_1.csv
    conda run -n guanganzhiyi python infer.py --ckpt moe_seqonly_best.pth \
        --npz npz/test_1_g01_movement_1.npz
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pywt
from scipy.ndimage import binary_closing

FS = 200.0                     # nominal device output rate (Hz)
WIN_SEC = 2.0                  # model window length (s)
N_OUT = int(round(FS * WIN_SEC))

# Same denoising settings as clean_imu.py CONFIG["step2_lowpass"].
WAVELET = "db4"
WAVELET_LEVEL = 4
WAVELET_MODE = "soft"
WAVELET_SCALE = 1.0

GRAVITY_G = 1.0                # accelerometer unit is g
GYRO_STATIC_SEC = 0.15         # bias is estimated on the quietest 150 ms

# Same activity detection as sliding_window_features.py CONFIG["active"].
ACC_THR_G = 0.02
GYRO_THR_DPS = 3.0
REL_FRAC = 0.15
CLOSE_SEC = 0.05
MIN_ACTIVE = 8

ACC_COLS = ["AccX(g)", "AccY(g)", "AccZ(g)"]
GYRO_COLS = ["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]
ANGLE_COLS = ["AngleX(deg)", "AngleY(deg)", "AngleZ(deg)"]
SEQ_CHANNELS = ["lin_acc_x", "lin_acc_y", "lin_acc_z",
                "gyro_x", "gyro_y", "gyro_z",
                "lin_acc_mag", "gyro_mag", "axis_proj",
                "jerk_mag", "gyro_rate_mag"]


def read_groups(path: str | Path) -> list[dict]:
    """Split the raw CSV into blank-line groups and parse the sensor columns.

    A separator line is either truly empty or consists only of empty cells.
    Every group is one complete gesture execution and must keep its own label.

    Parameters:
        path: Raw CSV path (header + rows, groups separated by blank lines).

    Returns:
        List of dicts with keys `movement_id`, `rows`, `acc`, `gyro`, `angles`
        and `t` (ProgramRuntime in seconds, sorted ascending).

    Example:
        groups = read_groups("test_1.csv")
        groups[0]["movement_id"], groups[0]["acc"].shape    # (1, (640, 3))
    """
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = [name.strip() for name in next(reader)]
        index = {name: i for i, name in enumerate(header)}
        missing = [c for c in ACC_COLS + GYRO_COLS + ANGLE_COLS + ["MovementId"]
                   if c not in index]
        if missing:
            raise KeyError(f"missing columns in {path.name}: {missing}")

        blocks: list[list[list[str]]] = []
        current: list[list[str]] = []
        for row in reader:
            # A separator row is empty or all-empty cells; data rows never are.
            if not any(cell.strip() for cell in row):
                if current:
                    blocks.append(current)
                    current = []
                continue
            current.append(row)
        if current:
            blocks.append(current)

    groups: list[dict] = []
    for block in blocks:
        def column(name: str) -> np.ndarray:
            return np.asarray([float(r[index[name]]) for r in block], dtype=float)

        movement_id = int(float(block[0][index["MovementId"]]))
        t = (column("ProgramRuntime(s)")
             if "ProgramRuntime(s)" in index
             else np.arange(len(block), dtype=float))
        order = np.argsort(t, kind="stable")
        groups.append({
            "movement_id": movement_id,
            "rows": len(block),
            "t": t[order],
            "acc": np.column_stack([column(c) for c in ACC_COLS])[order],
            "gyro": np.column_stack([column(c) for c in GYRO_COLS])[order],
            "angles": np.column_stack([column(c) for c in ANGLE_COLS])[order],
        })
    return groups


def wavelet_denoise(x: np.ndarray, wavelet: str = WAVELET,
                    level: int = WAVELET_LEVEL, mode: str = WAVELET_MODE,
                    threshold_scale: float = WAVELET_SCALE) -> np.ndarray:
    """Denoise a 1-D signal with Donoho's universal soft threshold.

    Parameters:
        x: Raw 1-D signal.
        wavelet: PyWavelets mother wavelet name.
        level: Decomposition level, clipped to the signal's maximum level.
        mode: "soft" or "hard" thresholding.
        threshold_scale: Multiplier on sigma * sqrt(2 ln n).

    Returns:
        Denoised signal truncated to the original length.

    Example:
        y = wavelet_denoise(np.random.randn(400))
    """
    x = np.asarray(x, dtype=np.float64).ravel().copy()
    if len(x) < 16:
        return x
    mother = pywt.Wavelet(wavelet)
    level = int(max(1, min(level, pywt.dwt_max_level(len(x), mother.dec_len))))
    coeffs = pywt.wavedec(x, mother, level=level)
    # Robust noise sigma from the finest detail band (median absolute deviation).
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    threshold = threshold_scale * sigma * np.sqrt(2.0 * np.log(len(x)))
    coeffs[1:] = [pywt.threshold(c, value=threshold, mode=mode)
                  for c in coeffs[1:]]
    return pywt.waverec(coeffs, mother)[:len(x)]


def unwrap_angles(angles: np.ndarray) -> np.ndarray:
    """Unwrap each attitude channel so +180/-180 jumps do not become 0.

    Parameters:
        angles: (N, 3) roll/pitch/yaw in degrees.

    Returns:
        (N, 3) array with every column unwrapped over 360 degrees.

    Example:
        unwrap_angles(np.array([[0., 0., 179.], [0., 0., -179.]]))[:, 2]
        # array([179., 181.])
    """
    out = np.array(angles, dtype=float, copy=True)
    for k in range(out.shape[1]):
        out[:, k] = np.unwrap(out[:, k], period=360.0)
    return out


def rpy_to_rotation(roll: np.ndarray, pitch: np.ndarray,
                    yaw: np.ndarray) -> np.ndarray:
    """Build ZYX intrinsic (yaw-pitch-roll) rotation matrices in a batch.

    Parameters:
        roll, pitch, yaw: Degree-valued arrays of equal length.

    Returns:
        (N, 3, 3) matrices mapping body vectors into the navigation frame.

    Example:
        R = rpy_to_rotation(np.zeros(5), np.zeros(5), np.zeros(5))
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


def remove_gravity(acc: np.ndarray, angles: np.ndarray,
                   g_value: float = GRAVITY_G) -> np.ndarray:
    """Subtract the sensor-frame gravity projection from raw acceleration.

    Parameters:
        acc: (N, 3) measured acceleration in g (gravity still included).
        angles: (N, 3) roll/pitch/yaw in degrees from the device fusion.
        g_value: Gravity magnitude in the acceleration unit (1.0 for g).

    Returns:
        (N, 3) linear acceleration in the same unit as the input.

    Example:
        a_lin = remove_gravity(acc, angles)
    """
    gravity_nav = np.array([0.0, 0.0, float(g_value)])
    rotation = rpy_to_rotation(angles[:, 0], angles[:, 1], angles[:, 2])
    gravity_body = np.einsum("nji,j->ni", rotation, gravity_nav)
    return np.asarray(acc, float) - gravity_body


def estimate_gyro_bias(gyro: np.ndarray, fs: float = FS,
                       static_sec: float = GYRO_STATIC_SEC) -> np.ndarray:
    """Estimate one gyro bias vector from the quietest slice of a gesture.

    Not every recording starts at rest, so the bias is taken from the window
    with the smallest mean |gyro|.  The window length is fixed in seconds of
    *assumed* samples, never derived from the BLE arrival stamps, because those
    stamps compress buffered bursts (e.g. 624 rows inside 16 ms).

    Parameters:
        gyro: (N, 3) angular velocity in deg/s.
        fs: Nominal sample rate used to size the quiet window.
        static_sec: Quiet-window length in seconds.

    Returns:
        (3,) bias vector in deg/s.

    Example:
        bias = estimate_gyro_bias(gyro)      # e.g. [-1.2, 0.3, -0.4]
    """
    k = int(max(5, round(static_sec * fs)))
    magnitude = np.linalg.norm(gyro, axis=1)
    if len(gyro) <= k:
        return gyro.mean(axis=0)
    moving = np.convolve(magnitude, np.ones(k) / k, mode="valid")
    start = int(np.argmin(moving))
    return gyro[start:start + k].mean(axis=0)


def stretch_to_grid(arr: np.ndarray, n_out: int = N_OUT) -> np.ndarray:
    """Resample a group onto the fixed window grid using the row index.

    The row index is the real sample counter; ProgramRuntime only marks BLE
    packet arrival and must not be used as a time axis.  Mapping index 0..n-1
    onto 0..n_out-1 is the upstream "stretch" windowing policy: the whole
    gesture is kept and its time scale changes by n/n_out.

    Parameters:
        arr: (n,) or (n, C) samples in acquisition order.
        n_out: Number of output samples (400 for 2 s at 200 Hz).

    Returns:
        (n_out,) or (n_out, C) float64 array.

    Example:
        wave = stretch_to_grid(np.arange(640.0), 400)     # shape (400,)
    """
    arr = np.asarray(arr, dtype=float)
    source = np.arange(arr.shape[0], dtype=float)
    target = np.linspace(0.0, arr.shape[0] - 1.0, n_out)
    if arr.ndim == 1:
        return np.interp(target, source, arr)
    return np.column_stack([np.interp(target, source, arr[:, c])
                            for c in range(arr.shape[1])])


def mask_segments(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the half-open index ranges of the contiguous True runs.

    Parameters:
        mask: 1-D boolean array.

    Returns:
        List of (start, stop) pairs.

    Example:
        mask_segments(np.array([0, 1, 1, 0, 1], bool))    # [(1, 3), (4, 5)]
    """
    edges = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def principal_axis(values: np.ndarray,
                   active: np.ndarray) -> tuple[np.ndarray, float]:
    """First principal component of the linear acceleration and its energy share.

    Parameters:
        values: (N, 3) linear acceleration in g.
        active: Boolean mask restricting the PCA to the motion samples.

    Returns:
        (direction, energy_ratio); the sign is fixed so the largest active
        excursion is positive.

    Example:
        axis, ratio = principal_axis(a_lin, active)
    """
    selected = values[active] if active.sum() >= 3 else values
    if len(selected) < 3:
        return np.array([1.0, 0.0, 0.0]), 0.0
    covariance = np.cov(selected - selected.mean(axis=0), rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(np.atleast_2d(covariance))
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    projection = values @ direction
    reference = projection[active] if active.sum() >= 3 else projection
    if len(reference) and abs(reference[int(np.argmax(np.abs(reference)))]) > 0:
        if reference[int(np.argmax(np.abs(reference)))] < 0:
            direction = -direction
    total = float(np.sum(eigenvalues))
    return direction, (float(np.max(eigenvalues) / total) if total > 0 else 0.0)


def build_sequence(a_lin: np.ndarray, gyro: np.ndarray,
                   fs: float = FS) -> tuple[np.ndarray, dict]:
    """Derive the eleven model channels from one gravity-free window.

    Parameters:
        a_lin: (N, 3) gravity-free linear acceleration in g.
        gyro: (N, 3) bias-corrected angular velocity in deg/s.
        fs: Sample rate of the window (200 Hz on the fixed grid).

    Returns:
        (seq, info): seq is (11, N) in the model's channel order; info holds
        the activity mask statistics and the principal-axis energy ratio.

    Example:
        seq, info = build_sequence(a_lin, gyro)
        seq.shape                    # (11, 400)
    """
    n = len(a_lin)
    acc_mag = np.linalg.norm(a_lin, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    # Adaptive thresholds: an absolute noise floor raised to a fraction of the
    # group's own 95th percentile, so gentle gestures still register as active.
    thr_a = max(ACC_THR_G, REL_FRAC * float(np.percentile(acc_mag, 95)))
    thr_w = max(GYRO_THR_DPS, REL_FRAC * float(np.percentile(gyro_mag, 95)))
    motion = (acc_mag > thr_a) | (gyro_mag > thr_w)
    close_len = max(1, int(round(CLOSE_SEC * fs)))
    motion = binary_closing(motion, structure=np.ones(close_len, bool),
                            border_value=0)
    active = motion
    if active.sum() < MIN_ACTIVE:
        active = np.ones(n, dtype=bool)

    # Derivatives are taken with the uniform 1/fs grid, then suppressed outside
    # the active region exactly like the training features.
    jerk = np.gradient(a_lin, 1.0 / fs, axis=0)
    gyro_rate = np.gradient(gyro, 1.0 / fs, axis=0)
    jerk[~active] = 0.0
    gyro_rate[~active] = 0.0

    axis_dir, axis_ratio = principal_axis(a_lin, active)
    projection = a_lin @ axis_dir

    seq = np.stack([
        a_lin[:, 0], a_lin[:, 1], a_lin[:, 2],
        gyro[:, 0], gyro[:, 1], gyro[:, 2],
        acc_mag, gyro_mag, projection,
        np.linalg.norm(jerk, axis=1),
        np.linalg.norm(gyro_rate, axis=1),
    ], axis=0).astype(np.float32)
    info = {"active_fraction": float(active.mean()),
            "axis_energy_ratio": axis_ratio}
    return seq, info


def convert_group(group: dict, denoise: bool = True) -> tuple[np.ndarray, dict]:
    """Run the full raw-group -> [11, 400] conversion for one gesture.

    Parameters:
        group: One dict returned by :func:`read_groups`.
        denoise: Apply the upstream wavelet soft threshold before gravity
            removal (keep True to match the training preprocessing).

    Returns:
        (seq, info) with seq shaped (11, 400) and info containing the label,
        gyro bias, row count and activity statistics.

    Example:
        seq, info = convert_group(read_groups("test_1.csv")[0])
    """
    acc = np.asarray(group["acc"], dtype=float)
    gyro = np.asarray(group["gyro"], dtype=float)
    angles = unwrap_angles(group["angles"])

    if denoise:
        acc = np.column_stack([wavelet_denoise(acc[:, k]) for k in range(3)])
        gyro = np.column_stack([wavelet_denoise(gyro[:, k]) for k in range(3)])

    bias = estimate_gyro_bias(gyro)
    gyro = gyro - bias
    a_lin = remove_gravity(acc, angles, GRAVITY_G)

    # Stretch the cleaned signals, not the raw stamps, so every channel shares
    # the same 400-point grid before the derivative-type features are built.
    a_lin = stretch_to_grid(a_lin, N_OUT)
    gyro = stretch_to_grid(gyro, N_OUT)

    seq, info = build_sequence(a_lin, gyro, FS)
    info.update({
        "movement_id": int(group["movement_id"]),
        "rows": int(group["rows"]),
        "gyro_bias": [float(v) for v in bias],
    })
    return seq, info


def convert_file(csv_path: str | Path, out_dir: str | Path,
                 denoise: bool = True) -> list[dict]:
    """Convert every blank-line group of a recording and save one NPZ each.

    Parameters:
        csv_path: Raw recording path.
        out_dir: Directory receiving `*.npz` files and `windows.csv`.
        denoise: Forwarded to :func:`convert_group`.

    Returns:
        List of per-window metadata dicts (also written to `windows.csv`).

    Example:
        windows = convert_file("test_1.csv", "npz")
    """
    csv_path = Path(csv_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = read_groups(csv_path)
    rows: list[dict] = []
    sequences = []
    labels = []
    for group_id, group in enumerate(groups, start=1):
        seq, info = convert_group(group, denoise=denoise)
        name = f"{csv_path.stem}_g{group_id:02d}_movement_{info['movement_id']}.npz"
        np.savez_compressed(out_dir / name, seq=seq.astype(np.float32),
                            movement_id=np.int64(info["movement_id"]))
        sequences.append(seq)
        labels.append(info["movement_id"])
        rows.append({
            "group_id": group_id,
            "movement_id": info["movement_id"],
            "rows": info["rows"],
            "gyro_bias_x": round(info["gyro_bias"][0], 4),
            "gyro_bias_y": round(info["gyro_bias"][1], 4),
            "gyro_bias_z": round(info["gyro_bias"][2], 4),
            "active_fraction": round(info["active_fraction"], 4),
            "axis_energy_ratio": round(info["axis_energy_ratio"], 4),
            "npz": name,
        })
        print(f"  group {group_id}  MovementId={info['movement_id']}  "
              f"rows={info['rows']}  ->  {name}  seq={seq.shape}")

    if sequences:
        combined = np.stack(sequences)            # [G, 11, 400]
        np.savez_compressed(out_dir / f"{csv_path.stem}_windows.npz",
                            seq=combined.astype(np.float32),
                            movement_id=np.asarray(labels, dtype=np.int64))

    with open(out_dir / "windows.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    """Parse the CLI, convert the requested recording and print a summary."""
    parser = argparse.ArgumentParser(
        description="Convert a blank-line grouped WT901 CSV into [11,400] NPZ windows")
    parser.add_argument("--csv", default="test_1.csv", help="raw recording (blank-line groups)")
    parser.add_argument("--out-dir", default="npz", help="output directory")
    parser.add_argument("--no-denoise", action="store_true",
                        help="skip the wavelet denoising step")
    args = parser.parse_args()

    print(f"converting {args.csv}  (fs={FS:.0f} Hz, window={WIN_SEC:.1f} s, "
          f"{N_OUT} points)")
    rows = convert_file(args.csv, args.out_dir, denoise=not args.no_denoise)
    print(f"\n{len(rows)} window(s) written to {Path(args.out_dir).resolve()}")
    print("channel order: " + ", ".join(SEQ_CHANNELS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
