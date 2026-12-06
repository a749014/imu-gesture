"""把多个新数据模型的概率平均后做 test_1 检验（只在推理端融合，训练仍用新数据）。"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import train_angle9 as t9
from imu_gesture.config import Config
from imu_gesture.model import build_model

RUNS = sys.argv[1:] or ["runs/a9-20261130-180852", "runs/a9-20261130-181016"]


def load(run):
    ck = torch.load(ROOT / run / "model.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    m = build_model(len(cfg.gestures), in_ch=ck.get("in_ch", 6))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    nn = 6 if ck.get("extra", {}).get("norm") == "angle-fixed" else None
    return m, np.asarray(ck["mean"], np.float32), np.asarray(ck["std"], np.float32), [g.label for g in cfg.gestures], len(cfg.gestures), nn, int(ck.get("in_ch", 6))


def probs(m, mean, std, X, nc):
    p = t9.probs_of(m, t9.zscore(X), mean, std)
    if p.shape[1] < nc:                     # 9 类模型补一个"无动作"位（不可达）
        p = np.hstack([p, np.zeros((len(p), nc - p.shape[1]))])
    return p


# 统一用 10 类的标签空间
NC = 10
labels = [g.label for g in __import__("imu_gesture.config", fromlist=["load_config"]).load_config(ROOT / "config" / "gestures.json").gestures]
models = [load(r) for r in RUNS]
chunks = t9.load_test1(True)

ok = 0
for mid, Xw, n in chunks:
    ps = []
    for m, mean, std, names, nc, nn, ich in models:
        X = Xw
        if ich and X.shape[2] != ich:
            if ich == 11:
                X = np.concatenate([X, np.linalg.norm(Xw[:, :, :3], axis=2)[:, :, None],
                                    np.linalg.norm(Xw[:, :, 3:6], axis=2)[:, :, None]], axis=2).astype(np.float32)
        p = t9.probs_of(m, t9.zscore(X, nn), mean, std)
        full = np.zeros((len(p), NC), np.float32)
        if nc == 9:
            full[:, :9] = p
        else:
            full[:, :] = p[:, :NC]
        ps.append(full.mean(0))
    avg = np.mean(ps, 0)
    pred = int(avg.argmax())
    true_name = labels[mid - 1]
    hit = pred == mid - 1
    ok += int(hit)
    print(f"  {true_name:6s} -> {labels[pred]:6s} {avg[pred]:.2f} {'OK' if hit else 'X'}")
print(f"[ensemble {[Path(r).name for r in RUNS]}] {ok}/{len(chunks)}")


