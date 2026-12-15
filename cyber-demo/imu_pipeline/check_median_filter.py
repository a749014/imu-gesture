# check_median_filter.py
"""Decide whether a median filter is needed to remove impulse spikes.

Indicators per channel (AccX/Y/Z, GyroX/Y/Z and AngleX/Y/Z):
  * spike ratio from local median + MAD thresholding,
  * second-difference peak index ("jump out and back" signature),
  * fraction of groups whose spike ratio crosses the threshold.

The three angle channels are unwrapped (±180° -> continuous) before the
statistics are computed, so a legitimate wrap-around is never counted as an
impulse spike.
"""
import argparse

import numpy as np
from scipy.signal import medfilt

from imu_common import (ACC_COLS, ANGLE_COLS, GYRO_COLS, aggregate_groups,
                        load_groups, print_group_summary)


def spike_ratio(x, k=6.0, win=11):
    """Return the fraction of samples that look like isolated spikes.

    Parameters:
        x: 1-D signal.
        k: Threshold in units of the robust (MAD-based) standard deviation.
        win: Median filter kernel length (odd).

    Returns:
        Spike fraction in [0, 1].

    Example:
        spike_ratio(x)  # 0.002 -> almost no spikes
    """
    med = medfilt(x, kernel_size=win)
    resid = x - med
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826
    return float(np.mean(np.abs(resid) > k * (mad + 1e-12)))


def jump_index(x):
    """Ratio of the 99.9th percentile of |second difference| to its median.

    Parameters:
        x: 1-D signal.

    Returns:
        Dimensionless jump index; spikes push this well above 50.

    Example:
        jump_index(x)  # 12 -> smooth, 400 -> spiky
    """
    d2 = np.abs(np.diff(x, n=2))
    return float(np.percentile(d2, 99.9) / (np.median(d2) + 1e-12))


def channel_signal(sub, col):
    """Extract one channel and remove ±180° wraps for the angle channels.

    Parameters:
        sub: One group DataFrame produced by ``load_groups``.
        col: Channel name, e.g. ``'AngleY(deg)'``.

    Returns:
        1-D float array. Angle columns are unwrapped into a continuous curve;
        acceleration and gyro columns are returned unchanged.

    Example:
        x = channel_signal(groups[0][3], 'AngleZ(deg)')
    """
    x = sub[col].to_numpy(float)
    if col in ANGLE_COLS:
        # A raw angle stream jumps by ±360° at the wrap point; unwrapping keeps
        # it continuous so the jump detector only reacts to real spikes.
        x = np.degrees(np.unwrap(np.radians(x)))
    return x


def main():
    """Print the median-filter decision table for every sensor channel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    args = parser.parse_args()

    # Every blank-line group is analysed on its own; metrics are then pooled
    # across repetitions so a boundary spike of one action cannot inflate the
    # statistics of another.
    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    # All nine sensor channels are checked; the angle trio goes through the
    # same detector after unwrapping, so wrapping and spikes are not confused.
    cols = ACC_COLS + GYRO_COLS + ANGLE_COLS
    per_group = aggregate_groups(
        groups,
        lambda sub: {c: spike_ratio(channel_signal(sub, c)) for c in cols},
        columns=cols)
    jumps = aggregate_groups(
        groups,
        lambda sub: {c: jump_index(channel_signal(sub, c)) for c in cols},
        columns=cols)

    print(f"{'通道':<14}{'尖刺比例(均值)':>16}{'尖刺比例(p95)':>15}"
          f"{'跳变指数(中位)':>16}{'被改动组占比':>13}   结论")
    print("-" * 92)
    verdicts = []
    for col in cols:
        r = per_group[col].to_numpy(float)
        j = jumps[col].to_numpy(float)
        need = (np.median(r) > 0.005) or (np.median(j) > 50)
        verdicts.append(need)
        affected = float(np.mean(r > 0.005))
        print(f"{col:<14}{np.mean(r):>15.2%}{np.percentile(r, 95):>15.2%}"
              f"{np.median(j):>16.1f}{affected:>13.1%}"
              f"   {'需要' if need else '不需要'}")

    print("\n===== 总体结论 =====")
    needs = [c for c, need in zip(cols, verdicts) if need]
    if needs:
        print("检测到脉冲型异常点，建议先做中值滤波（窗口 3~7，奇数），再考虑低通滤波。")
        print("顺序口诀：先剔尖刺 → 再低通。顺序反了尖刺会被摊开污染整段信号。")
        print(f"需要中值滤波的通道：{', '.join(needs)}")
        if any(c in ANGLE_COLS for c in needs):
            print("角度通道：请在解卷绕后的连续角度上做中值滤波，"
                  "再把结果折回 ±180°；")
            print("          角度本身已是融合输出，若平滑可只对 acc/gyro 滤波。")
    else:
        print("未检测到明显尖刺，可跳过中值滤波。")
    print_angle_note = ("角度三轴先解卷绕再统计，"
                        "避免正常的 ±180° 回绕被误判为尖刺。")
    print(f"\n注：{print_angle_note}")
    print("    统计均在每个空行动作组内部完成，不会跨动作组拼接。")


if __name__ == '__main__':
    main()
