# wavelet_denoise.py
"""Wavelet threshold denoising (Donoho's classic universal threshold).

Best suited to offline dataset cleaning: it is non-causal and needs the
whole signal, so it is not usable for real-time inference.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pywt

from imu_common import load_groups, print_group_summary, setup_matplotlib_cjk

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def wavelet_denoise(x, wavelet='db4', level=None):
    """Denoise a 1-D signal with soft-thresholded wavelet coefficients.

    Parameters:
        x: 1-D signal.
        wavelet: PyWavelets mother wavelet name ('db4' or 'sym6' work well).
        level: Decomposition level; auto-chosen (max 4) when None.

    Returns:
        Denoised signal truncated/padded to ``len(x)``.

    Example:
        y = wavelet_denoise(df['GyroX(deg/s)'].to_numpy(float))
    """
    # PyWavelets requires a writable contiguous buffer (pandas may hand out
    # read-only views), so always copy into a fresh float64 array.
    x = np.array(x, dtype=np.float64, copy=True).ravel()
    if level is None:
        level = min(4, pywt.dwt_max_level(len(x), pywt.Wavelet(wavelet).dec_len))
    coeffs = pywt.wavedec(x, wavelet, level=level)

    # Estimate noise sigma from the finest detail band, then the universal
    # threshold lambda = sigma * sqrt(2 * ln N).
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    uthresh = sigma * np.sqrt(2 * np.log(len(x)))

    # Index 0 is the approximation band; shrink only the detail bands.
    coeffs[1:] = [pywt.threshold(c, value=uthresh, mode='soft') for c in coeffs[1:]]
    out = pywt.waverec(coeffs, wavelet)
    return out[:len(x)]


def main():
    """Denoise the GyroX channel and save a before/after plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    parser.add_argument('--column', default='GyroX(deg/s)',
                        help='Signal to denoise')
    args = parser.parse_args()

    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    # Wavelet denoising is applied per group. Running it on a concatenated
    # stream would leak across action boundaries: the universal threshold is
    # estimated from the whole record and waverec adds edge ringing there.
    ratios, rms_values = [], []
    first = None
    for group_id, mid, recording_id, sub in groups:
        x = sub[args.column].to_numpy(float)
        if len(x) < 16:
            continue
        y = wavelet_denoise(x)
        rms = float(np.std(x - y))
        rms_values.append(rms)
        ratios.append(rms / (x.std() + 1e-12))
        if first is None:
            first = (group_id, mid, sub, x, y)

    print(f"通道: {args.column}（{len(rms_values)} 个动作组）")
    print(f"被去除成分的 RMS: 中位 {np.median(rms_values):.4f}, "
          f"均值 {np.mean(rms_values):.4f}")
    print(f"占原始 σ 的比例: 中位 {np.median(ratios):.1%} "
          f"(范围 {np.min(ratios):.1%} ~ {np.max(ratios):.1%})")

    group_id, mid, sub, x, y = first
    setup_matplotlib_cjk()
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(sub['t_sec'], x, lw=0.5, alpha=0.5, label='raw')
    ax.plot(sub['t_sec'], y, lw=1.0, label='wavelet denoised')
    ax.legend()
    ax.set_xlabel('t (s)')
    ax.set_ylabel(args.column)
    ax.set_title(f'示例：动作组 {group_id} (MovementId={mid}, {len(sub)} 点)')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'wavelet.png')
    plt.savefig(out, dpi=120)
    plt.close(fig)
    print(f"对比图已保存为 {out}")

    print("""
使用要点
  小波基    db4 或 sym6（形状接近 IMU 信号，重构误差小）
  分解层数  100 Hz 采样下 4 层 ≈ 把 3~6 Hz 以上逐步剥掉
  阈值模式  soft 更平滑（推荐）；hard 保幅值更好但有振铃
  处理对象  陀螺仪收益最大；加速度计必须先去重力再小波
  局限      非因果、整段处理，不适合在线实时推理，适合离线清洗
""")


if __name__ == '__main__':
    main()
