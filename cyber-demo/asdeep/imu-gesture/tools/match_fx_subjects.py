"""给 features.zip 的 1505 个窗口猜“这是谁录的”。

新数据没有被试列，但用户确认这 6 个人就是旧数据里的 6 个人（S01–S05、S07）。
这里用旧数据学一个“按信号风格认人”的最近质心分类器，再对每个连续块投票。

用法：
    python -m tools.match_fx_subjects
输出：data/features_v1/fx_subject_map.csv（行号, 块号, 预测被试, 置信度）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imu_gesture.config import load_config  # noqa: E402
from imu_gesture.data import discover_trials  # noqa: E402

FEAT_DIR = Path("data/features_v1/features")
OUT = Path("data/features_v1/fx_subject_map.csv")


def window_feats(x: np.ndarray) -> np.ndarray:
    """(T,6) -> 固定长度描述子：每通道 mean/std/rms/absmax + 通道间相关性。"""
    m = x.mean(0)
    s = x.std(0)
    rms = np.sqrt((x ** 2).mean(0))
    amax = np.abs(x).max(0)
    c = np.corrcoef(x.T)
    corr = c[np.triu_indices(6, 1)]
    corr = np.nan_to_num(corr)
    return np.concatenate([m, s, rms, amax, corr])


def main() -> None:
    cfg = load_config("config/gestures.json")
    cfg.window_size = 400

    acc = pd.read_csv(FEAT_DIR / "seq_lin_acc.csv", encoding="utf-8-sig")
    gyro = pd.read_csv(FEAT_DIR / "seq_gyro.csv", encoding="utf-8-sig")
    n = len(acc)
    A = acc.drop(columns=["MovementId"]).to_numpy().reshape(n, 3, 400).transpose(0, 2, 1)
    G = gyro.drop(columns=["MovementId"]).to_numpy().reshape(n, 3, 400).transpose(0, 2, 1)
    labels = acc["MovementId"].to_numpy()
    X_new = np.stack([window_feats(np.concatenate([A[i], G[i]], axis=1)) for i in range(n)])

    trials = discover_trials("data/real", cfg, gravity=None)
    X_old, y_old = [], []
    for t in trials:
        x = t.samples.astype(np.float64)
        if len(x) < 400:
            pad = 400 - len(x)
            x = np.pad(x, ((pad // 2, pad - pad // 2), (0, 0)))
        else:
            x = x[:400]
        X_old.append(window_feats(x))
        y_old.append(t.subject)
    X_old = np.stack(X_old)
    y_old = np.array(y_old)

    mu, sd = X_old.mean(0), X_old.std(0) + 1e-6
    Xo = (X_old - mu) / sd
    Xn = (X_new - mu) / sd

    subjects = sorted(set(y_old))
    cent = np.stack([Xo[y_old == s].mean(0) for s in subjects])

    # 用留一法看“认人”本身靠不靠谱
    d = ((Xo[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    pred_old = np.array(subjects)[d.argmin(1)]
    acc_old = (pred_old == y_old).mean()
    print(f"[基准] 旧数据上用最近质心认人，逐窗口准确率 = {acc_old:.3f}（{len(y_old)} 个 trial）")
    for s in subjects:
        m = y_old == s
        print(f"        {s}: n={m.sum():3d}  命中 {(pred_old[m] == s).mean():.2f}")

    d2 = ((Xn[:, None, :] - cent[None, :, :]) ** 2).sum(-1)
    pred_new = np.array(subjects)[d2.argmin(1)]
    conf = 1.0 / (1.0 + d2.min(1))  # 只做相对排序用

    # 按块投票（块 = MovementId 回落的边界）
    bounds = [0] + [i for i in range(1, n) if labels[i] < labels[i - 1]] + [n]
    rows = []
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        votes = pd.Series(pred_new[a:b]).value_counts()
        best = votes.index[0]
        rows.append({
            "block": k + 1,
            "start": a, "end": b - 1, "n": b - a,
            "pred_subject": best,
            "vote_share": float(votes.iloc[0] / (b - a)),
            "votes": ",".join(f"{s}:{c}" for s, c in votes.items()),
            "classes": ",".join(map(str, sorted(set(labels[a:b].tolist())))),
        })
    df = pd.DataFrame(rows)
    print("\n[块投票]")
    print(df.to_string(index=False))

    full = pd.DataFrame({
        "row": np.arange(n), "MovementId": labels,
        "block": np.repeat(np.arange(1, len(rows) + 1), np.diff(bounds)),
        "pred_subject": pred_new, "conf": conf,
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(OUT, index=False, encoding="utf-8")
    print(f"\n[save] 逐窗口预测 -> {OUT}")


if __name__ == "__main__":
    main()
