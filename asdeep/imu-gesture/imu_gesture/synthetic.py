"""合成 9 类指尖手势数据，用于在真实采集数据到位前跑通并验证整条流水线。

信号在"世界坐标系"里生成（x 右、y 上、z 朝外），再乘一个随机姿态旋转到
传感器坐标系，并叠加 1g 重力——这样去重力模块也能被真实地检验。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config

GRAVITY = 9.80665


def _rot(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def _bump(t: np.ndarray, t0: float, dur: float, amp: float) -> np.ndarray:
    """单方向"加速-减速"型加速度包络（sin 一整周期）。"""
    u = (t - t0) / dur
    out = np.zeros_like(t)
    m = (u >= 0) & (u <= 1)
    out[m] = amp * np.sin(2 * np.pi * u[m])
    return out


def _impulse(t: np.ndarray, t0: float, amp: float) -> np.ndarray:
    sigma = 0.012
    x = (t - t0)
    m = (x >= -3 * sigma) & (x <= 3 * sigma)
    out = np.zeros_like(t)
    out[m] = amp * np.exp(-0.5 * (x[m] / sigma) ** 2)
    return out


def synth_trial(
    gesture: str,
    fs: int,
    rng: np.random.Generator,
    duration: float = 2.6,
) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(duration * fs))
    t = np.arange(n) / fs
    acc = np.zeros((n, 3))
    gyro = np.zeros((n, 3))

    t0 = rng.uniform(0.35, 0.55)
    event = np.zeros(n, dtype=np.int64)

    if gesture == "idle":
        # 静止/悬空：只有重力 + 漂移 + 噪声，用来压误触发
        drift = 0.05 * np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t + rng.uniform(0, 6.28))
        acc[:, 0] += drift * rng.uniform(0.5, 1.0)
        acc[:, 1] += drift * rng.uniform(0.2, 0.6)
        acc[:, 2] += drift * rng.uniform(0.1, 0.4)
        gyro += rng.normal(0, 0.4, gyro.shape)
        event[:] = 1
        start = end = None

    elif gesture.startswith("swipe_") and gesture not in ("swipe_back_forth",):
        dur = rng.uniform(0.85, 1.1)
        amp = rng.uniform(2.4, 3.6)
        axis = {"swipe_up": 1, "swipe_down": 1, "swipe_left": 0, "swipe_right": 0}[gesture]
        sign = {"swipe_up": 1.0, "swipe_down": -1.0, "swipe_left": 1.0, "swipe_right": -1.0}[gesture]
        acc[:, axis] += sign * _bump(t, t0, dur, amp)
        # 伴随的轻微俯仰/横滚
        gyro[:, 1 - axis] += sign * _bump(t, t0, dur, 0.25 * amp)
        start = t0
        end = t0 + dur

    elif gesture in ("circle_cw", "circle_ccw"):
        dur = rng.uniform(1.2, 1.5)
        direction = 1.0 if gesture == "circle_cw" else -1.0
        omega = direction * 2 * np.pi / dur * rng.uniform(0.9, 1.1)
        r = 0.025
        u = (t - t0) / dur
        m = (u >= 0) & (u <= 1)
        theta = 2 * np.pi * np.clip(u, 0, 1)
        acc[m, 0] += -r * omega**2 * np.cos(theta[m])
        acc[m, 1] += -r * omega**2 * np.sin(theta[m])
        gyro[m, 2] += omega
        gyro[m, 0] += 0.15 * omega * np.sin(2 * np.pi * 2 * u[m])
        start, end = t0, t0 + dur

    elif gesture in ("single_tap", "double_tap"):
        start = t0
        amp = rng.uniform(25.0, 45.0)
        acc[:, 2] += _impulse(t, t0, amp)
        # 敲击后的高频衰减振荡
        ring = np.exp(-((t - t0) / 0.05)) * (t >= t0) * np.sin(2 * np.pi * 110 * (t - t0))
        acc[:, 2] += 3.0 * amp / 40 * ring
        end = t0 + 0.08
        if gesture == "double_tap":
            gap = rng.uniform(0.15, 0.4)
            acc[:, 2] += _impulse(t, t0 + gap, amp * rng.uniform(0.8, 1.1))
            acc[:, 2] += 3.0 * amp / 40 * np.exp(-((t - t0 - gap) / 0.05)) * (t >= t0 + gap) * np.sin(
                2 * np.pi * 110 * (t - t0 - gap)
            )
            end = t0 + gap + 0.08

    elif gesture == "swipe_back_forth":
        dur = rng.uniform(2.5, 3.2)
        amp = rng.uniform(2.6, 3.6)
        cycles = 2.0
        u = (t - t0) / dur
        m = (u >= 0) & (u <= 1)
        acc[m, 0] += amp * np.sin(2 * np.pi * cycles * u[m])
        gyro[m, 1] += 0.5 * amp * np.cos(2 * np.pi * cycles * u[m])
        start, end = t0, t0 + dur

    else:
        raise ValueError(f"unknown gesture {gesture}")

    # 手指落到桌面 / 抬起的冲击尖峰（所有手势共有）
    if start is not None and end is not None:
        press = _impulse(t, start - 0.03, rng.uniform(6, 10))
        lift = _impulse(t, end + 0.02, rng.uniform(4, 8))
        acc[:, 2] += press + lift

        # 事件标签：0 悬空 / 1 接触 / 2 按下 / 3 抬起
        event[(t >= start) & (t <= end)] = 1
        event[int(round((start - 0.03) * fs))] = 2
        event[min(n - 1, int(round((end + 0.02) * fs)))] = 3

    # 传感器姿态：世界系 -> 传感器系
    R = _rot(
        rng.uniform(-0.35, 0.35),
        rng.uniform(-0.15, 0.15),
        rng.uniform(-0.15, 0.15),
    )
    acc_world = acc + np.array([0.0, 0.0, GRAVITY])  # 叠加重力
    acc_dev = acc_world @ R.T
    gyro_dev = gyro @ R.T

    # 噪声 + 个体差异（静止样本覆盖更低的噪声，贴近真实"放桌上"的极静状态）
    sigma = rng.uniform(0.01, 0.3) if gesture == "idle" else rng.uniform(0.12, 0.35)
    acc_dev += rng.normal(0, sigma, acc_dev.shape)
    gyro_dev += rng.normal(0, sigma * 0.06, gyro_dev.shape)

    return np.concatenate([acc_dev, gyro_dev], axis=1), event


def main() -> None:
    ap = argparse.ArgumentParser(description="生成合成手势数据（9 类）")
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--config", default="config/gestures.json")
    ap.add_argument("--subjects", type=int, default=10)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fs = cfg.sample_rate
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    total = 0
    for s in range(1, args.subjects + 1):
        for g in cfg.gestures:
            for k in range(1, args.trials + 1):
                samples, event = synth_trial(g.name, fs, rng)
                n = len(samples)
                t = np.arange(n) / fs
                # 落盘时按维特 IMU 的惯例写成 deg/s，训练时由 load_trial 统一转回 rad/s
                gyro_deg = np.rad2deg(samples[:, 3:])
                name = f"subj{s:02d}_t{k:03d}_{g.name}.csv"
                header = "time,ax,ay,az,gx,gy,gz,label,subject_id,trial_id,event"
                with open(out / name, "w", encoding="utf-8", newline="") as fh:
                    fh.write(header + "\n")
                    for i in range(n):
                        fh.write(
                            f"{t[i]:.4f},{samples[i,0]:.4f},{samples[i,1]:.4f},{samples[i,2]:.4f},"
                            f"{gyro_deg[i,0]:.4f},{gyro_deg[i,1]:.4f},{gyro_deg[i,2]:.4f},"
                            f"{g.label},S{s:02d},T{k:03d},{event[i]}\n"
                        )
                total += 1
    print(f"[ok] 生成 {total} 个 trial -> {out}")


if __name__ == "__main__":
    main()
