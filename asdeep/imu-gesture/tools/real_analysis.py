"""分析带 MovementId 的真实导出：切分动作 burst 并打印特征，用于推断 Id -> 手势 的对应关系。

用法: python tools/real_analysis.py "data_1(3).csv"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACC = ["AccX(g)", "AccY(g)", "AccZ(g)"]
GYR = ["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]


def bursts(samples: np.ndarray, fs: float, thr: float = 12.0,
           min_gap: float = 0.25, min_len: float = 0.35, pad: float = 0.25):
    """按角速度能量切出动作段（含前后 pad），返回 [(start, end), ...] 采样点索引。"""
    gyro_mag = np.linalg.norm(samples[:, 3:], axis=1)
    active = gyro_mag > thr
    if not active.any():
        return []
    # 合并间隔小于 min_gap 的活动段
    idx = np.flatnonzero(active)
    groups = []
    start = prev = idx[0]
    gap = int(min_gap * fs)
    for i in idx[1:]:
        if i - prev > gap:
            groups.append((start, prev))
            start = i
        prev = i
    groups.append((start, prev))

    pad_n = int(pad * fs)
    min_n = int(min_len * fs)
    out = []
    for s, e in groups:
        if e - s < min_n:
            continue
        out.append((max(0, s - pad_n), min(len(samples) - 1, e + pad_n)))
    return out


def main() -> None:
    path = Path(sys.argv[1])
    df = pd.read_csv(path, encoding="utf-8-sig")
    t = df["ProgramRuntime(s)"].to_numpy(float)
    samples = df[ACC + GYR].to_numpy(float)
    samples[:, :3] *= 9.80665  # g -> m/s^2

    for mid, g in df.groupby("MovementId"):
        seg = samples[g.index.to_numpy()]
        tt = t[g.index.to_numpy()]
        dt = np.diff(tt)
        dt = dt[(dt > 1e-4) & (dt < 0.05)]
        fs = float(np.clip(1.0 / np.median(dt), 50, 250))
        bs = bursts(seg, fs)
        print(f"\n== MovementId {mid}  fs≈{fs:.0f}Hz  段 {len(seg)} 点 / {tt[-1]-tt[0]:.1f}s  burst {len(bs)} 个")
        rows = []
        for s, e in bs:
            b = seg[s:e]
            dur = (e - s) / fs
            gz = b[:, 5].mean()
            gmag = np.linalg.norm(b[:, 3:], axis=1).mean()
            ax, ay, az = (b[:, i] - np.median(b[:, i]) for i in range(3))
            rows.append(dict(
                dur=round(dur, 2),
                ax_std=round(float(np.std(ax)), 2), ay_std=round(float(np.std(ay)), 2),
                az_std=round(float(np.std(az)), 2),
                gx=round(float(b[:, 3].mean()), 0), gy=round(float(b[:, 4].mean()), 0),
                gz=round(float(gz), 0), gmag=round(float(gmag), 0),
                peak_a=round(float(np.abs(b[:, :3]).max()), 1),
            ))
        for r in rows[:6]:
            print("   ", r)
        if len(rows) > 6:
            print(f"    ... 共 {len(rows)} 个")


if __name__ == "__main__":
    main()
