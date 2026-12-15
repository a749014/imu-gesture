# six_face_calibration.py
"""Six-face accelerometer calibration (per-axis bias and scale factor).

Model per axis:  a_measured = S * a_true + b
Solving from the "+face" and "-face" means:
    bias  = (p + n) / 2
    scale = (p - n) / 2      (should be ~1.0 in g)

The interaction collector needs the optional ``witmotion`` package and real
hardware; without them the script only demonstrates the solver on the CSV.
"""
import argparse
import os

import numpy as np

from imu_common import ACC_COLS, load_groups, print_group_summary

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FACES = ['+X down', '-X down', '+Y down', '-Y down', '+Z down', '-Z down']


def solve_bias_scale(samples):
    """Solve per-axis accelerometer bias and scale from six face samples.

    Parameters:
        samples: Mapping ``face name -> (N, 3)`` or ``(3,)`` accelerometer data.
            The six face keys must be exactly ``FACES``.

    Returns:
        ``(bias, scale)`` as 3-element numpy arrays in g units.

    Example:
        bias, scale = solve_bias_scale({'+X down': arr, ...})
    """
    means = {k: np.mean(np.atleast_2d(v), axis=0) for k, v in samples.items()}
    p = np.array([means['+X down'][0], means['+Y down'][1], means['+Z down'][2]])
    n = np.array([means['-X down'][0], means['-Y down'][1], means['-Z down'][2]])
    bias = (p + n) / 2
    scale = (p - n) / 2
    return bias, scale


def apply_calibration(acc, bias, scale):
    """Apply the bias/scale correction to a ``(N, 3)`` acceleration array.

    Parameters:
        acc: Measured accelerations in g.
        bias: Per-axis bias from ``solve_bias_scale``.
        scale: Per-axis scale from ``solve_bias_scale``.

    Returns:
        Calibrated accelerations, same shape as ``acc``.

    Example:
        acc_cal = apply_calibration(acc, bias, scale)
    """
    return (acc - bias) / scale


def interactive_collect(port='COM3', seconds=5.0):
    """Collect the six face samples from a live WitMotion sensor.

    Parameters:
        port: Serial port of the module (e.g. 'COM3' or '/dev/ttyUSB0').
        seconds: Sampling duration per face.

    Returns:
        Mapping ``face name -> (N, 3)`` numpy array.

    Example:
        samples = interactive_collect('/dev/ttyUSB0')
    """
    from witmotion import WT901     # pip install pywitmotion (optional)
    import time

    samples = {}
    imu = WT901(port)
    try:
        for face in FACES:
            input(f"\n将 [{face}] 面朝下水平静置，按回车开始采集 {seconds} 秒...")
            buf = []
            t0 = time.time()
            while time.time() - t0 < seconds:
                d = imu.get_accel()
                buf.append([d['x'], d['y'], d['z']])
                time.sleep(0.01)
            samples[face] = np.array(buf)
            print(f"  均值: {np.mean(buf, axis=0)}")
    finally:
        imu.close()
    return samples


def main():
    """Run the solver (demo data by default) and save calibration.yaml."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', default=None, help='CSV path')
    parser.add_argument('--group', type=int, default=None,
                        help='MovementId to analyse; default None = all')
    parser.add_argument('--interactive', action='store_true',
                        help='Collect real samples from a WitMotion sensor')
    parser.add_argument('--port', default='/dev/ttyUSB0')
    args = parser.parse_args()

    if args.interactive:
        samples = interactive_collect(args.port)
    else:
        print("六面标定解算框架（用 --interactive 采集真实数据后运行）：\n")
        samples = {
            '+X down': np.array([[1.012, 0.031, -0.018]]),
            '-X down': np.array([[-0.994, 0.028, 0.011]]),
            '+Y down': np.array([[0.029, 1.008, -0.015]]),
            '-Y down': np.array([[0.033, -0.991, 0.009]]),
            '+Z down': np.array([[0.026, -0.014, 1.009]]),
            '-Z down': np.array([[-0.021, 0.017, -0.996]]),
        }

    bias, scale = solve_bias_scale(samples)
    print(f"加速度计零偏 bias  (g): {bias}")
    print(f"加速度计尺度 scale    : {scale}  (理想 1.0)")
    print(f"尺度误差 (%): {(scale - 1) * 100}")

    # Calibration values are a property of the sensor, so they must be solved
    # on static data, not on concatenated gestures. Here we only demonstrate
    # the solver and then apply it group-by-group.
    groups = load_groups(args.path, group=args.group)
    print_group_summary(groups)
    print()

    mag_before, mag_after = [], []
    for group_id, mid, recording_id, sub in groups:
        acc = sub[ACC_COLS].to_numpy(float)
        acc_cal = apply_calibration(acc, bias, scale)
        mag_before.append(np.linalg.norm(acc, axis=1).mean())
        mag_after.append(np.linalg.norm(acc_cal, axis=1).mean())

    print(f"\n校正前合加速度均值（{len(groups)} 组平均）: "
          f"{np.mean(mag_before):.4f} g")
    print(f"校正后合加速度均值（{len(groups)} 组平均）: "
          f"{np.mean(mag_after):.4f} g  (静止时应≈1)")
    print("注：data_1.csv 是运动数据，此处合加速度不等于 1 属正常现象。")
    print("   每个动作组单独统计，不跨组拼接。")

    out = os.path.join(OUT_DIR, 'imu_calibration.yaml')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(f"acc_bias_g: {bias.tolist()}\n")
        f.write(f"acc_scale: {scale.tolist()}\n")
    print(f"\n标定参数已保存至 {out}")


if __name__ == '__main__':
    main()
