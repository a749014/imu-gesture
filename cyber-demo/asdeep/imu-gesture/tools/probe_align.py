"""对比：动作只占窗口一部分时，加“活动段对齐”前后准确率。

用法：python -X utf8 -m tools.probe_align [--runs runs/20261120-125433,runs/20261120-131814]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from imu_gesture.data import activity_align
from imu_gesture.model import load_checkpoint

G = 9.80665


def resample(x: np.ndarray, n: int) -> np.ndarray:
    pos = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


def compress(x: np.ndarray, ratio: float) -> np.ndarray:
    n = max(8, int(round(len(x) * ratio)))
    y = resample(x, n)
    out = np.zeros_like(x)
    s = (len(x) - n) // 2
    out[s:s + n] = y
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/20261120-125433")
    ap.add_argument("--dir", default="data/windows_v2")
    ap.add_argument("--per-class", type=int, default=20)
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.csv"))
    by_cls: dict[int, list[Path]] = {}
    for f in files:
        by_cls.setdefault(int(f.stem.split("_m")[-1]), []).append(f)
    cache: dict[int, list[np.ndarray]] = {}
    for mid, ps in by_cls.items():
        arrs = []
        for p in ps[: args.per_class]:
            df = pd.read_csv(p)
            acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
            gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180
            arrs.append(np.hstack([acc, gyro]))
        cache[mid] = arrs

    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        ck = load_checkpoint(Path(run) / "model.pt", "cpu")["ckpt"]
        model = load_checkpoint(Path(run) / "model.pt", "cpu")["model"]
        mean, std = np.asarray(ck["mean"]), np.asarray(ck["std"])
        print(f"\n=== {run} ===")
        print(f"{'占空比':<10}{'不对齐':>10}{'对齐后':>10}")
        for ratio in (1.0, 0.5, 0.33, 0.22):
            ok_raw = ok_align = n = 0
            for mid, arrs in cache.items():
                for x in arrs:
                    z = compress(x, ratio) if ratio < 1 else x
                    for use_align, box in ((False, [0]), (True, [0])):
                        zz = activity_align(z) if use_align else z
                        xn = (zz - mean) / std
                        with torch.no_grad():
                            pr = torch.softmax(model(torch.tensor(xn.T[None], dtype=torch.float32)), 1)
                        pred = int(pr.argmax())
                        if use_align:
                            ok_align += int(pred == mid - 1)
                        else:
                            ok_raw += int(pred == mid - 1)
                    n += 1
            print(f"{ratio:>8.0%}{ok_raw / n:>11.0%}{ok_align / n:>10.0%}")


if __name__ == "__main__":
    main()
