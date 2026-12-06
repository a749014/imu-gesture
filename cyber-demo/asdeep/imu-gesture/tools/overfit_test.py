"""最小过拟合测试：64 个窗口能否被记住？定位训练管线 bug。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn

from imu_gesture.config import load_config
from imu_gesture.data import discover_trials, make_windows, fit_scaler
from imu_gesture.model import build_model
from imu_gesture.train import WindowDataset

cfg = load_config("config/gestures.json")
trials = discover_trials("data/real", cfg)
X, y, groups, subjects = make_windows(trials, cfg)

rng = np.random.default_rng(0)
idx = rng.choice(len(X), 128, replace=False)
Xs, ys = X[idx], y[idx]
mean, std = fit_scaler(Xs)
ds = WindowDataset(Xs, ys, mean, std)
xb = torch.stack([ds[i][0] for i in range(len(ds))])
yb = torch.tensor([ds[i][1] for i in range(len(ds))])
print("xb", tuple(xb.shape), "yb", yb.shape, "X 归一化后 |mean|=", float(xb.abs().mean()))

model = build_model(cfg.n_classes)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
crit = nn.CrossEntropyLoss()
for ep in range(1, 61):
    model.train()
    logits = model(xb)
    loss = crit(logits, yb)
    opt.zero_grad(); loss.backward(); opt.step()
    if ep % 5 == 0 or ep == 1:
        acc = (logits.argmax(1) == yb).float().mean().item()
        print(f"  ep {ep:2d} loss={loss.item():.3f} acc={acc:.3f}")
