# allan_variance.py
"""Allan variance / deviation analysis for gyroscope noise characterisation.

WARNING: only static data is meaningful. The script auto-selects samples
whose accelerometer magnitude is close to 1 g, and warns when that leaves
too little data (this dataset is a gesture recording, so it is short).
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from imu_common import (GYRO_COLS, estimate_sample_rate, load_groups,
                        print_group_summary, setup_matplotlib_cjk)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def allan_deviation(x, fs, max_clusters=50):
    """Compute the overlapping-free Allan deviation curve.

    Parameters:
        x: Static 1-D rate signal (deg/s).
        fs: Sampling rate in Hz.
        max_clusters: Number of logarithmic cluster sizes to evaluate.

    Returns:
        ``(taus, adev)`` arrays, taus in seconds, adev in deg/s.

    Example:
        taus, adev = allan_deviation(gyro_static, fs)
    """
    x = np.asarray(x, float)
    n_total = len(x)
    if n_total < 10:
        return np.array([]), np.array([])

    theta = np.cumsum(x) / fs                       # integrate rate -> angle

    raw_taus = np.logspace(0, np.log10(max(2, n_total / 9)),
                           max_clusters).astype(int)
    taus = np.unique(raw_taus)

    adev, tau_out = [], []
    for m in taus:                                  # m = samples per cluster
        n = n_total // m
        if n < 2:
            continue
        # Cluster averages: last integrated value of each block / block time.
        block_angle = theta[:n * m].reshape(n, m)[:, -1]
        block_rate = block_angle / (m / fs)
        diffs = np.diff(block_rate)
        # Allan deviation = sqrt(mean(diff^2) / 2)
        adev.append(np.sqrt(np.mean(diffs ** 2) / 2))
        tau_out.append(m / fs)
    return np.array(tau_out), np.array(adev)


def fit_arw(tau, adev):
    """Fit the -1/2 slope region and return Angle Random Walk.

    Parameters:
        tau: Allan time clusters in seconds.
        adev: Allan deviation values.

    Returns:
        ``(arw, slope)`` with arw in deg/sqrt(h); ``(None, None)`` if the
        curve is too short to fit.

    Example:
        arw, slope = fit_arw(taus, adev)
    """
    if len(tau) < 4:
        return None, None
    mask = (tau > tau[1]) & (tau < tau[len(tau) // 4])
    if mask.sum() < 3:
        return None, None
    coef = np.polyfit(np.log10(tau[mask]), np.log10(adev[mask]), 1)
    # adev*1 at tau=1 s is in deg/s; convert to deg/sqrt(h)
    arw = 10 ** coef[1] * np.sqrt(3600)
    return float(arw), float(coef[0])


def main():
    """Run Allan analysis on the automatically detected static samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    # Static samples are collected *inside each action group* and each group's
    # static run is integrated on its own. Concatenating static chunks from
    # different groups would create artificial jumps at every seam and ruin
    # the Allan deviation curve.
    static_runs = {col: [] for col in GYRO_COLS}
    total_rows = 0
    static_rows = 0
    for group_id, mid, recording_id, sub in groups:
        total_rows += len(sub)
        acc_mag = np.sqrt(sub['AccX(g)'] ** 2 + sub['AccY(g)'] ** 2
                          + sub['AccZ(g)'] ** 2)
        static_mask = (np.abs(acc_mag - 1.0) < 0.05).to_numpy()
        if not static_mask.any():
            continue
        # Split the static mask into contiguous runs so gaps stay gaps.
        edges = np.r_[0, np.flatnonzero(np.diff(static_mask.astype(int)) != 0) + 1,
                      len(static_mask)]
        for start, end in zip(edges[:-1], edges[1:]):
            if not static_mask[start] or (end - start) < 10:
                continue
            static_rows += end - start
            for col in GYRO_COLS:
                static_runs[col].append(
                    sub[col].to_numpy(float)[start:end])

    print(f"静止样本占比: {static_rows / max(total_rows, 1):.1%} "
          f"({static_rows} 点, 来自 "
          f"{len(static_runs[GYRO_COLS[0]])} 段静止窗口)")
    if static_rows < 2 * 200:
        print("⚠ 静止样本不足 2 秒/通道，Allan 曲线只能作为量级参考；"
              "正式标定请录制几分钟以上的纯静止数据。")

    setup_matplotlib_cjk()
    fig, ax = plt.subplots(figsize=(9, 6))
    for col in GYRO_COLS:
        # Each static run is integrated separately and the Allan deviations are
        # averaged, which is the standard way to combine several static logs.
        curves = []
        for run in static_runs[col]:
            fs_run = estimate_sample_rate(
                np.arange(len(run), dtype=float) / 200.0)
            tau, adev = allan_deviation(run, fs_run)
            if len(tau):
                curves.append((tau, adev))
        if not curves:
            print(f"{col}: 静止样本太少，跳过")
            continue
        # Use the common tau grid of the shortest curve, then average.
        n_common = min(len(t) for t, _ in curves)
        tau = curves[0][0][:n_common]
        adev = np.mean([a[:n_common] for _, a in curves], axis=0)
        ax.loglog(tau, adev, marker='.', label=col)
        arw, slope = fit_arw(tau, adev)
        if arw is not None:
            print(f"{col}: ARW ≈ {arw:.3f} deg/√h "
                  f"(短时区拟合斜率 {slope:.2f}, 理想 -0.5)")
        else:
            print(f"{col}: 曲线过短，无法拟合 ARW")

    ax.set_xlabel('τ (s)')
    ax.set_ylabel('Allan 偏差 (deg/s)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'allan.png')
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"Allan 曲线已保存为 {out}")


if __name__ == '__main__':
    main()
