"""诊断：为什么“离线 0.99”经 UI/实时链路后变差。

核心怀疑：训练窗口是把一次动作**拉伸铺满** 2 秒（特征表 win_mode=0），
而实时是固定 2 秒窗，动作只占其中一部分，其余是静止 —— 模型看到的是“压缩版动作”。

本脚本直接对 features3 的窗口做几种“时间占空比”变换，比较模型准确率：
  A 原样（动作铺满 2 秒，训练分布）
  B 压到一半再补零（动作占 50%）
  C 压到 1/3 再补零（动作占 33%）
  D 压到 1/4 再补零（动作占 25%）
依次看准确率掉多少。

用法：python -X utf8 -m tools.probe_live_gap [--run runs/20261120-125433] [--per-class 20]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from imu_gesture.model import build_model, load_checkpoint

G = 9.80665


def load_norm(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    ck = load_checkpoint(path, "cpu")["ckpt"]
    return np.asarray(ck["mean"]), np.asarray(ck["std"]), ck["config"]


def resample(x: np.ndarray, n: int) -> np.ndarray:
    idx = np.linspace(0, len(x) - 1, n)
    return np.stack([np.interp(idx, np.arange(len(x)), x[:, c]) for c in range(x.shape[1])], axis=1)


def compress_to(x: np.ndarray, ratio: float, align: str = "center") -> np.ndarray:
    n = max(8, int(round(len(x) * ratio)))
    y = resample(x, n)
    out = np.zeros((len(x), x.shape[1]))
    if align == "start":
        out[:n] = y
    elif align == "end":
        out[-n:] = y
    else:
        s = (len(x) - n) // 2
        out[s:s + n] = y
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/20261120-125433")
    ap.add_argument("--dir", default="data/windows_v2")
    ap.add_argument("--per-class", type=int, default=20)
    args = ap.parse_args()

    run = Path(args.run)
    mean, std, cfgd = load_norm(run / "model.pt")
    labels = [g["label"] for g in cfgd["gestures"]]
    model = load_checkpoint(run / "model.pt", "cpu")["model"]

    by_cls: dict[int, list[Path]] = {}
    for f in sorted(Path(args.dir).glob("*.csv")):
        by_cls.setdefault(int(f.stem.split("_m")[-1]), []).append(f)

    variants = {"A 原样(铺满2s)": 1.0, "B 50%": 0.5, "C 33%": 0.33, "D 25%": 0.25}
    print(f"模型 {run.name}；每类 {args.per_class} 个窗口\n")
    print(f"{'类别':<10}" + "".join(f"{k:>14}" for k in variants))
    total = {k: 0 for k in variants}
    n_all = 0
    for mid in sorted(by_cls):
        row = f"{labels[mid - 1]:<10}"
        for k, ratio in variants.items():
            ok = 0
            picks = by_cls[mid][: args.per_class]
            for p in picks:
                df = pd.read_csv(p)
                acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
                gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180
                x = np.hstack([acc, gyro])
                if ratio < 1.0:
                    x = compress_to(x, ratio)
                xn = (x - mean) / std
                with torch.no_grad():
                    prob = torch.softmax(
                        model(torch.tensor(xn.T[None], dtype=torch.float32)), dim=1
                    ).numpy()[0]
                ok += int(prob.argmax() == mid - 1)
            row += f"{ok / len(picks):>13.0%}"
            total[k] += ok
        n_all += len(picks)
        print(row)
    print(f"{'总体':<10}" + "".join(f"{total[k] / n_all:>13.0%}" for k in variants))


if __name__ == "__main__":
    main()
