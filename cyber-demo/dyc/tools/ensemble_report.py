"""复现"四模型概率融合"在 test_1.csv 上的逐段结果，并导出错误段明细。

融合定义（与 imu_gesture/engine.py 的 `_predict` 完全一致）：
  1. 每个模型把同一段窗口各自前向，得到属于**自己标签空间**的 softmax；
  2. 把 9 类模型的输出按标签名映射到统一的 10 类空间（"无动作"位补 0）；
  3. 每段内所有滑窗的概率先求平均 → 得到该模型对这一段的一个概率向量；
  4. 四个模型的段级概率向量再等权平均 → argmax 即融合预测。

用法（conda activate guanganzhiyi）：
    python -m tools.ensemble_report
    python -m tools.ensemble_report --csv ../test_1.csv --out report/charts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]

RUNS = [
    "runs/a9-20261130-180852",
    "runs/a9-20261130-181016",
    "runs/a9-20261130-181233",
    "runs/a9-20261130-181743",
]
G = 9.80665
W, STRIDE = 400, 40


def load_engine_heads():
    """用 RecognitionEngine 加载四个头，复用它与训练一致的预处理（去重力/角度/逐窗zscore）。"""
    import sys

    sys.path.insert(0, str(ROOT))
    from imu_gesture.engine import RecognitionEngine

    eng = RecognitionEngine([ROOT / r for r in RUNS], config_path=ROOT / "config" / "gestures.json")
    return eng


def segments(df: pd.DataFrame) -> list[tuple[int, int, int]]:
    """按 MovementId 连续段切分，返回 [(mid, start_row, end_row)]。"""
    out, i, n = [], 0, len(df)
    while i < n:
        mid = int(df["MovementId"].iloc[i])
        j = i
        while j < n and int(df["MovementId"].iloc[j]) == mid:
            j += 1
        out.append((mid, i, j))
        i = j
    return out


def segment_windows(acc: np.ndarray, gyr: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """把一段 (N,3)+(N,3)+(N,3) 切成 (K,400,9) 窗口，短段尾部补零。

    角度通道用"相对首帧"的 unwrap 轨迹，与训练侧 angle_rel 语义一致。
    """
    n = len(acc)
    if n < W:
        pad = W - n
        acc = np.vstack([acc, np.zeros((pad, 3))])
        gyr = np.vstack([gyr, np.zeros((pad, 3))])
        ang = np.vstack([ang, np.repeat(ang[-1:], pad, axis=0)])
        n = W
    starts = list(range(0, n - W + 1, STRIDE))
    if starts[-1] != n - W:
        starts.append(n - W)
    rel = ang - ang[0]
    return np.stack([np.hstack([acc[s:s + W], gyr[s:s + W], rel[s:s + W]]) for s in starts]).astype(np.float32)


def main() -> None:
    """逐段跑四个模型 + 融合，打印/落盘每个模型与融合的预测、置信、真值。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT.parent / "test_1.csv"))
    ap.add_argument("--out", default=str(ROOT / "report" / "charts"))
    args = ap.parse_args()

    import sys

    sys.path.insert(0, str(ROOT))
    from imu_gesture.config import load_config
    from imu_gesture.orientation import remove_gravity

    cfg = load_config(ROOT / "config" / "gestures.json")
    labels = [g.label for g in cfg.gestures]
    eng = load_engine_heads()
    heads = [h["run"] for h in eng._heads]

    df = pd.read_csv(args.csv)
    df = df[pd.to_numeric(df["MovementId"], errors="coerce").notna()].reset_index(drop=True)

    rows = []
    for mid, a, b in segments(df):
        sub = df.iloc[a:b]
        acc = sub[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(np.float64) * G
        gyr = np.deg2rad(sub[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(np.float64))
        ang = np.degrees(np.unwrap(np.radians(sub[["AngleX(deg)", "AngleY(deg)", "AngleZ(deg)"]].
                                            to_numpy(np.float64)), axis=0, period=2 * np.pi))
        if np.median(np.linalg.norm(acc, axis=1)) > 5.5:      # 含重力 → 先减掉（与训练口径一致）
            acc = remove_gravity(acc, gyr, 200.0)
        X = segment_windows(acc, gyr, ang)

        # ---- 每个模型：段内滑窗概率平均 → 段级概率向量 ----
        seg_probs, per_model, per_model_conf = [], [], []
        for h in eng._heads:
            # 复用 engine._prepare：逐窗 z-score + 模型自带 mean/std + 9 通道角度
            with torch.no_grad():
                probs = np.stack([
                    torch.softmax(h["model"](eng._prepare(w, h)), dim=1).numpy()[0]
                    for w in X
                ])
            full = np.zeros((len(probs), len(labels)), np.float32)
            full[:, :len(probs[0])] = probs
            seg_p = full.mean(0)                              # 段内滑窗概率平均
            seg_probs.append(seg_p)
            per_model.append(int(seg_p.argmax()))
            per_model_conf.append(float(seg_p.max()))

        # ---- 融合：四个段级概率向量等权平均 ----
        fused = np.mean(seg_probs, 0)
        pred = int(fused.argmax())

        row = {
            "mid": mid,
            "true": labels[mid - 1],
            "fused_pred": labels[pred],
            "fused_conf": float(fused[pred]),
            "hit": bool(pred == mid - 1),
            "n_samples": int(b - a),
            "n_windows": int(len(X)),
            "top3": [[labels[i], round(float(fused[i]), 3)]
                     for i in np.argsort(-fused)[:3]],
        }
        for run, p, c in zip(heads, per_model, per_model_conf):
            row[run.split("-")[-1]] = f"{labels[p]}({c:.2f})"
        rows.append(row)

    # ---- 打印 ----
    print(f"{'#':>2} {'真实':<8} {'融合预测':<8} {'置信':>5}  {'命中':<4} "
          + " ".join(f"{h.split('-')[-1]:<14}" for h in heads))
    for k, r in enumerate(rows, 1):
        print(f"{k:>2} {r['true']:<8} {r['fused_pred']:<8} {r['fused_conf']:>5.2f}  "
              f"{'OK' if r['hit'] else 'X ':<4} "
              + " ".join(f"{r[h.split('-')[-1]]:<14}" for h in heads))

    n_gesture = sum(1 for r in rows if r["mid"] <= 9)
    hit_gesture = sum(1 for r in rows if r["mid"] <= 9 and r["hit"])
    hit_all = sum(r["hit"] for r in rows)
    print(f"\n[融合] 全 {len(rows)} 段命中 {hit_all}；18 段手势命中 {hit_gesture}/{n_gesture}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ensemble_test1.json").write_text(
        json.dumps({"runs": RUNS, "rows": rows,
                    "hit_all": hit_all, "hit_gesture": hit_gesture, "n_gesture": n_gesture},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(rows).drop(columns=["top3"]).to_csv(out / "ensemble_test1.csv",
                                                    index=False, encoding="utf-8-sig")
    print("saved", out / "ensemble_test1.json")


if __name__ == "__main__":
    main()
