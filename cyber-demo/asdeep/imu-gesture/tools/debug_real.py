"""诊断真实数据管线的数值状态：单位、重力、每类信号强度。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file, make_windows

cfg = load_config("config/gestures.json")
root = Path("data/real")

files = sorted(root.glob("*.csv"))
files = [p for p in files if not p.name.startswith("_")]
by_cls = {}
for p in files:
    label = p.stem.split("_", 2)[-1]
    by_cls.setdefault(label, []).append(p)

print(f"文件 {len(files)}  类别 {len(by_cls)}")
print("\n每类原始信号（读 CSV 原值）:")
for label, ps in sorted(by_cls.items()):
    p = ps[0]
    df = pd.read_csv(p, encoding="utf-8-sig")
    acc = df[[c for c in df.columns if c.startswith("Acc")]].to_numpy()
    gyr = df[[c for c in df.columns if c.startswith("Gyro")]].to_numpy()
    print(f"  {label:<18} acc|max|={np.abs(acc).max():7.2f}g  acc_mean={acc.mean():7.3f}  "
          f"gyro|max|={np.abs(gyr).max():7.1f}°/s  rows={len(df)}")

print("\n处理后的 trial（去重力后，单位 m/s² 与 rad/s）:")
seen = set()
for p in files:
    label = p.stem.split("_", 2)[-1]
    if label in seen:
        continue
    seen.add(label)
    tr = max(load_trials_from_file(p, cfg), key=len)
    s = tr.samples
    acc_norm = np.linalg.norm(s[:, :3], axis=1)
    print(f"  {label:<18} label_id={tr.label_id}  fs={tr.fs:6.1f}  n={len(s):4d}  "
          f"acc|mean|={acc_norm.mean():6.2f}  acc|max|={acc_norm.max():6.2f}  "
          f"gyro|max|={np.abs(s[:, 3:]).max():6.2f} rad/s")

print("\n窗口与标签分布:")
trials = []
for p in files:
    try:
        trials.extend(load_trials_from_file(p, cfg))
    except Exception as exc:
        print(f"  [skip] {p.name}: {exc}")
X, y, groups, subjects = make_windows(trials, cfg)
print(f"X {X.shape}  y {y.shape}  被试 {len(set(subjects))}")
print("y 分布:", np.bincount(y, minlength=cfg.n_classes).tolist())
print(f"X 每通道均值 {np.abs(X).mean(axis=(0, 2)).round(3).tolist()}")
print(f"X 每通道 std  {X.std(axis=(0, 2)).round(3).tolist()}")
print(f"X 全局 min={X.min():.2f} max={X.max():.2f}  NaN={np.isnan(X).sum()}  Inf={np.isinf(X).sum()}")

# 线性可分性探测：用每个窗口的统计特征做“留一被试”最近类均值分类
feat = np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)
present = [c for c in range(cfg.n_classes) if (y == c).sum() > 0]
accs = []
for subj in sorted(set(subjects)):
    tr = subjects != subj
    te = ~tr
    mu = np.stack([feat[tr & (y == c)].mean(0) for c in present])
    pred = np.argmin(((feat[te][:, None, :] - mu[None]) ** 2).sum(-1), axis=1)
    accs.append(float((pred == y[te]).mean()))
print(f"最近类均值（留一被试）acc = {np.mean(accs):.3f}  各折 {np.round(accs, 2).tolist()}（随机≈0.11）")
