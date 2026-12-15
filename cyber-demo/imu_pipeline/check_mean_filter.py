# check_mean_filter.py
"""Decide whether a moving-average (smoothing) filter is worthwhile.

Three indicators per channel:
  * high-frequency energy ratio (FFT energy above 20 Hz),
  * sigma drop after a short moving average,
  * approximate static-segment noise level.
"""
import argparse

import numpy as np
from scipy.signal import fftconvolve

from imu_common import (ACC_COLS, GYRO_COLS, aggregate_groups,
                        estimate_group_sample_rate, load_groups,
                        print_group_summary)


def moving_average(x, win):
    """Apply a centred moving average with a boxcar kernel.

    Parameters:
        x: 1-D signal.
        win: Kernel length in samples (>= 1).

    Returns:
        Smoothed signal the same length as ``x``.

    Example:
        moving_average(np.arange(10.0), 3)
    """
    kernel = np.ones(win) / win
    return fftconvolve(x, kernel, mode='same')


def high_freq_ratio(x, fs, cutoff=20.0):
    """Return the fraction of signal energy above ``cutoff`` Hz.

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cutoff: Frequency boundary in Hz.

    Returns:
        Energy ratio in [0, 1].

    Example:
        high_freq_ratio(x, fs, cutoff=20.0)  # 0.03 -> quite clean
    """
    x = np.asarray(x, float)
    x = x - x.mean()
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    total = spec.sum()
    hf = spec[freqs > cutoff].sum()
    return float(hf / (total + 1e-12))


def main():
    """Print the moving-average decision table for every sensor channel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    cols = ACC_COLS + GYRO_COLS

    def group_metrics(sub):
        """Return HF energy ratio and smoothing gain for one action group."""
        fs = estimate_group_sample_rate(sub)
        win = max(3, int(0.05 * fs))          # 50 ms window for this group
        values = {}
        for col in cols:
            x = sub[col].to_numpy(float)
            y = moving_average(x, win)
            values[f'{col}|hf'] = high_freq_ratio(x, fs, cutoff=20)
            values[f'{col}|drop'] = 1 - y.std() / (x.std() + 1e-12)
        return values

    stats = aggregate_groups(groups, group_metrics)
    print(f"{'通道':<14}{'高频能量占比(中位)':>19}{'平滑后σ降幅(中位)':>19}   结论")
    print("-" * 68)
    verdicts = []
    for col in cols:
        r = np.median(stats[f'{col}|hf'].to_numpy(float))
        drop = np.median(stats[f'{col}|drop'].to_numpy(float))
        need = (r > 0.10) and (drop > 0.15)
        verdicts.append(need)
        print(f"{col:<14}{r:>18.1%}{drop:>18.1%}   {'需要' if need else '不需要'}")

    print("\n===== 总体结论 =====")
    if sum(verdicts) >= 3:
        print("多数通道高频噪声明显，建议使用平滑类滤波。")
        print("⚠ 注意：均值滤波对尖刺敏感，请先运行 check_median_filter.py，")
        print("   若存在尖刺应先用中值滤波，均值滤波仅作备选。")
    else:
        print("信号本身较干净，均值滤波收益有限，可以不用。")
    print("\n注：每个空行动作组独立估计采样率并独立计算，再取组间中位数。")


if __name__ == '__main__':
    main()
