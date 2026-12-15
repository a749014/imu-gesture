# gravity_removal.py
"""Remove the gravity component from accelerometer data using AngleX/Y/Z.

The WitMotion module already outputs fused attitude angles, so we only need
to rotate the navigation-frame gravity vector into the body frame:
    a_linear = a_raw - R^T * [0, 0, g]
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from imu_common import (ACC_COLS, ANGLE_COLS, load_groups, print_group_summary,
                        setup_matplotlib_cjk)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def rpy_to_R(roll, pitch, yaw):
    """Build a batch of ZYX intrinsic (yaw-pitch-roll) rotation matrices.

    Parameters:
        roll, pitch, yaw: Degree-valued arrays of equal length.

    Returns:
        Array of shape ``(N, 3, 3)`` mapping body vectors to navigation frame.

    Example:
        R = rpy_to_R(df['AngleX(deg)'], df['AngleY(deg)'], df['AngleZ(deg)'])
    """
    r, p, y = np.radians(roll), np.radians(pitch), np.radians(yaw)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)

    R = np.zeros((len(r), 3, 3))
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = cy * sp * sr - sy * cr
    R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp
    R[:, 1, 1] = sy * sp * sr + cy * cr
    R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp
    R[:, 2, 1] = cp * sr
    R[:, 2, 2] = cp * cr
    return R


def remove_gravity(acc_xyz, angles, unit_is_g=True):
    """Subtract the sensor-frame gravity projection from raw acceleration.

    Parameters:
        acc_xyz: ``(N, 3)`` measured acceleration.
        angles: ``(N, 3)`` roll/pitch/yaw in degrees.
        unit_is_g: True when accelerations are in g (``AccX(g)`` columns).

    Returns:
        ``(N, 3)`` linear acceleration in the same unit as the input.

    Example:
        a_lin = remove_gravity(df[ACC_COLS].to_numpy(),
                               df[ANGLE_COLS].to_numpy())
    """
    g_vec = np.array([0.0, 0.0, 1.0 if unit_is_g else 9.81])
    R = rpy_to_R(angles[:, 0], angles[:, 1], angles[:, 2])
    # g_body = R^T @ g_nav, computed in a batch with einsum.
    g_body = np.einsum('nji,j->ni', R, g_vec)
    return acc_xyz - g_body


def main():
    """Compare raw vs gravity-free acceleration and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    args = parser.parse_args()

    # Gravity is removed inside every group separately: the attitude angles
    # wrap/jump at a group boundary, so a concatenated stream would show
    # artificial "gravity spikes" that do not exist in the real motion.
    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    raw_std, lin_std = [], []
    yaw_diffs, raw_mag, lin_mag = [], [], []
    first_group = None
    for group_id, mid, recording_id, sub in groups:
        acc = sub[ACC_COLS].to_numpy(float)
        ang = sub[ANGLE_COLS].to_numpy(float)
        a_lin = remove_gravity(acc, ang, unit_is_g=True)
        raw_std.append(acc.std(axis=0))
        lin_std.append(a_lin.std(axis=0))
        raw_mag.append(np.linalg.norm(acc, axis=1).mean())
        lin_mag.append(np.linalg.norm(a_lin, axis=1).mean())

        # yaw-independence check: yaw rotation must not change gravity at all.
        ang_no_yaw = ang.copy()
        ang_no_yaw[:, 2] = 0.0
        yaw_diffs.append(np.abs(a_lin - remove_gravity(
            acc, ang_no_yaw, unit_is_g=True)).max())

        if first_group is None:
            first_group = (group_id, mid, sub, acc, a_lin)

    raw_std = np.mean(raw_std, axis=0)
    lin_std = np.mean(lin_std, axis=0)
    print(f"去重力前后对比（{len(groups)} 个动作组的平均标准差）:")
    for i, col in enumerate(ACC_COLS):
        print(f"  {col}: {raw_std[i]:.4f} g → {lin_std[i]:.4f} g")
    print(f"  |a| 均值: raw {np.mean(raw_mag):.4f} g → "
          f"linear {np.mean(lin_mag):.4f} g")
    print(f"  yaw 置零前后的最大差异: {np.max(yaw_diffs):.5f} g (应接近 0)")

    # Plot one representative group so the time axis stays a single action.
    group_id, mid, sub, acc, a_lin = first_group
    setup_matplotlib_cjk()
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    t = sub['t_sec']
    for i, col in enumerate(ACC_COLS):
        axes[i].plot(t, acc[:, i], lw=0.5, alpha=0.5, label='raw')
        axes[i].plot(t, a_lin[:, i], lw=0.8, label='linear (no gravity)')
        axes[i].set_ylabel(col)
        axes[i].legend(loc='upper right')
    axes[-1].set_xlabel('t (s)')
    fig.suptitle(f'去重力示例：动作组 {group_id} (MovementId={mid}, '
                 f'{len(sub)} 点)')
    plt.tight_layout()
    out = os.path.join(OUT_DIR, 'gravity_removed.png')
    plt.savefig(out, dpi=120)
    plt.close(fig)

    # Persist the linear acceleration of EVERY group, separated by blank lines
    # exactly like the source file, so the group structure is preserved.
    csv_out = os.path.join(OUT_DIR, 'acc_linear.csv')
    with open(csv_out, 'w', encoding='utf-8') as handle:
        handle.write(f"group_id,MovementId,{','.join(ACC_COLS)}\n")
        for group_id, mid, recording_id, sub in groups:
            acc = sub[ACC_COLS].to_numpy(float)
            ang = sub[ANGLE_COLS].to_numpy(float)
            a_lin = remove_gravity(acc, ang, unit_is_g=True)
            for row in a_lin:
                handle.write(f"{group_id},{mid},"
                             f"{row[0]:.6f},{row[1]:.6f},{row[2]:.6f}\n")
            handle.write("\n")
    print(f"\n曲线图: {out}\n线性加速度: {csv_out}")
    print("注：acc_linear.csv 保留空行分组，可直接用 load_groups() 读回。")


if __name__ == '__main__':
    main()
