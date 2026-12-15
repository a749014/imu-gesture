# check_butter_filter.py
"""Decide whether a Butterworth low-pass filter is worthwhile.

Produces:
  * ``psd.png`` — 3x3 Welch PSD grid covering all nine sensor channels
    (AccX/Y/Z, GyroX/Y/Z, AngleX/Y/Z) so you can see where signal energy
    and the noise floor live for each axis,
  * a table of residual RMS removed by different cut-off frequencies.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')     # headless-safe backend
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, welch

from imu_common import (ACC_COLS, ANGLE_COLS, ALL_COLS, GYRO_COLS,
                        ensure_single_signal, estimate_group_sample_rate,
                        load_groups, print_group_summary,
                        setup_matplotlib_cjk)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# All nine sensor channels: 3 accel, 3 gyro and 3 fused angle streams.
ALL_COLS = ACC_COLS + GYRO_COLS + ANGLE_COLS
CHANNEL_GROUPS = [('Acc', ACC_COLS), ('Gyro', GYRO_COLS), ('Angle', ANGLE_COLS)]


def apply_lowpass(x, fs, cutoff, order=4):
    """Zero-phase Butterworth low-pass (forward + backward filtering).

    Parameters:
        x: 1-D signal.
        fs: Sampling rate in Hz.
        cutoff: Cut-off frequency in Hz.
        order: Filter order (4 is a good default).

    Returns:
        Filtered signal with the same shape as ``x``.

    Example:
        y = apply_lowpass(x, fs, cutoff=15)
    """
    b, a = butter(order, cutoff / (fs / 2), btype='low')
    return filtfilt(b, a, x)


def main():
    """Save the PSD figure and print the residual-RMS decision table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    setup_matplotlib_cjk()

    # Welch PSD per group, then averaged across groups: a boundary transient
    # between two actions would otherwise dominate the spectrum.
    cutoffs = [5, 10, 15, 20, 30]
    psd_acc = {col: [] for col in ALL_COLS}
    noise = {col: {c: [] for c in cutoffs} for col in ALL_COLS}
    freqs = None

    for group_id, mid, recording_id, sub in groups:
        sub = ensure_single_signal(sub)
        fs = estimate_group_sample_rate(sub)
        for col in ALL_COLS:
            sig = sub[col].to_numpy(float)
            f, p = welch(sig - sig.mean(), fs, nperseg=min(1024, len(sig) // 4))
            if freqs is None:
                freqs = f
            elif len(f) == len(freqs):
                psd_acc[col].append(p)
            for cutoff in cutoffs:
                y = apply_lowpass(sig, fs, cutoff)
                noise[col][cutoff].append(
                    float(np.sqrt(np.mean((sig - y) ** 2))))

    # 3 x 3 grid: one panel per channel (Acc / Gyro / Angle rows, X/Y/Z columns).
    fig, axes = plt.subplots(3, 3, figsize=(16, 10), sharex=True)
    for row, (group_name, cols) in enumerate(CHANNEL_GROUPS):
        for col_idx, col in enumerate(cols):
            ax = axes[row, col_idx]
            if psd_acc[col]:
                ax.semilogy(freqs, np.mean(psd_acc[col], axis=0) + 1e-15,
                            lw=0.9, color='tab:blue')
            ax.axvline(10, color='r', ls='--', alpha=0.6)
            ax.axvline(20, color='orange', ls='--', alpha=0.6)
            ax.grid(True, which='both', alpha=0.3)
            ax.set_title(col, fontsize=10)
            if col_idx == 0:
                ax.set_ylabel('PSD')
            if row == 2:
                ax.set_xlabel('Frequency (Hz)')
    fig.suptitle('Welch PSD（各动作组平均）— 九个传感器通道 '
                 '(red=10 Hz, orange=20 Hz)')
    plt.tight_layout()
    psd_path = os.path.join(OUT_DIR, 'psd.png')
    plt.savefig(psd_path, dpi=120)
    plt.close(fig)
    print(f"频谱图已保存为 {psd_path}\n")

    print(f"{'通道':<14}" + "".join(f"{c:>10} Hz" for c in cutoffs) + "    建议")
    print("-" * 75)
    for col in ALL_COLS:
        gains = [np.mean(noise[col][c]) for c in cutoffs]
        row = f"{col:<14}" + "".join(f"{v:>12.4f}" for v in gains)
        need = gains[-2] > 0.3 * gains[0] and gains[0] > 0.01
        row += "    " + ("建议使用" if need else "收益不大")
        print(row)

    print("""
===== 判读指南 =====
1. 打开 psd.png：若曲线在 20 Hz 以上仍有明显"噪声平台"，低通收益大；
2. 表格中某截止频率下的 RMS 明显大于 0，说明该频段以上确实是噪声；
3. 手势有效频段一般 <10 Hz：推荐 cutoff=15 Hz（留点余量）、4 阶 butter + filtfilt；
4. cutoff 过低(<5 Hz)会抹掉挥手瞬态 → 分类特征失真；过高(>30 Hz)则噪声残留。
5. 所有数值均为「每组单独滤波 → 组间取平均」，不会有跨动作组拼接伪影。
""")


if __name__ == '__main__':
    main()
