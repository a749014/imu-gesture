"""把 features.zip 里的 400 点窗口特征还原成训练管线能吃的 CSV。

features/seq_lin_acc.csv + features/seq_gyro.csv 其实就是每个 2 秒窗口的
6 通道信号（线性加速度 x/y/z、角速度 x/y/z），一行一个窗口。
本脚本把它们写成 data/windows_v1/ 下的单窗口 CSV：

    ProgramRuntime(s),MovementId,AccX(g),AccY(g),AccZ(g),
    GyroX(deg/s),GyroY(deg/s),GyroZ(deg/s),
    AngleX(deg),AngleY(deg),AngleZ(deg),LinearAcc,DeviceName

- 加速度已是线性加速度（去重力后，m/s²），这里换算成 g 写进 "(g)" 列，
  管线读入时会乘回 9.80665，数值不变。
- LinearAcc=1 是给 data.py 的标记：这段信号已经去过重力，别再减一次。
- DeviceName=FX 让这一批窗口归到被试 "FX"（特征文件里没有被试列）。

用法：
    python -m tools.build_feature_csvs            # 默认 features 目录
    python -m tools.build_feature_csvs --src data/features_v1/features --out data/windows_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665
FS = 200.0
N = 400


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/features_v1/features")
    ap.add_argument("--out", default="data/windows_v1")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个窗口（调试用）")
    ap.add_argument("--holdout-every", type=int, default=0,
                    help="每 N 个窗口留一个当测试（DeviceName 标记为 holdout-name，其余为 FXA），0 = 不分")
    ap.add_argument("--holdout-name", default="FXB",
                    help="被留出的那部分窗口的 DeviceName（默认 FXB）")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    acc = pd.read_csv(src / "seq_lin_acc.csv", encoding="utf-8-sig")
    gyro = pd.read_csv(src / "seq_gyro.csv", encoding="utf-8-sig")

    labs_a = acc["MovementId"].to_numpy()
    labs_g = gyro["MovementId"].to_numpy()
    if len(acc) != len(gyro) or not np.array_equal(labs_a, labs_g):
        raise SystemExit("seq_lin_acc 与 seq_gyro 的行数/标签不一致，无法按行对齐")

    acc_cols = [c for c in acc.columns if c != "MovementId"]
    gyro_cols = [c for c in gyro.columns if c != "MovementId"]
    if len(acc_cols) != 3 * N or len(gyro_cols) != 3 * N:
        raise SystemExit(f"列数不对：acc={len(acc_cols)} gyro={len(gyro_cols)}，期望 {3 * N}")

    A = acc[acc_cols].to_numpy(dtype=np.float64).reshape(len(acc), 3, N).transpose(0, 2, 1)
    W = gyro[gyro_cols].to_numpy(dtype=np.float64).reshape(len(gyro), 3, N).transpose(0, 2, 1)
    labels = labs_a.astype(np.int64)

    t = np.arange(N, dtype=np.float64) / FS
    made = 0
    skipped = 0
    n = len(labels) if not args.limit else min(args.limit, len(labels))
    for i in range(n):
        a = A[i] / G  # m/s^2 -> g
        w = W[i]
        if not (np.isfinite(a).all() and np.isfinite(w).all()):
            skipped += 1
            continue
        df = pd.DataFrame({
            "ProgramRuntime(s)": t,
            "MovementId": np.full(N, labels[i], dtype=np.int64),
            "AccX(g)": a[:, 0], "AccY(g)": a[:, 1], "AccZ(g)": a[:, 2],
            "GyroX(deg/s)": w[:, 0], "GyroY(deg/s)": w[:, 1], "GyroZ(deg/s)": w[:, 2],
            "AngleX(deg)": 0.0, "AngleY(deg)": 0.0, "AngleZ(deg)": 0.0,
            "LinearAcc": 1,
            "DeviceName": (args.holdout_name if (args.holdout_every and i % args.holdout_every == 0) else "FXA"),
        })
        name = f"fx_{i:05d}_m{int(labels[i])}.csv"
        df.to_csv(out / name, index=False, encoding="utf-8")
        made += 1

    print(f"[build] 写出 {made} 个窗口 CSV 到 {out}（跳过 {skipped} 个含 NaN 的）")
    from collections import Counter
    print("[build] MovementId 分布:", dict(sorted(Counter(labels[:n].tolist()).items())))


if __name__ == "__main__":
    main()
