"""把一个带 MovementId 的导出 CSV 转成"整组"格式（严格 11 列 + 组间空行）。

用法:
    python tools\build_grouped_csv.py --file "data_1(3).csv" --out grouped_input.csv

转换规则（与 imu_gesture/grouped.py 的要求一致）:
- 只保留 11 列: ProgramRuntime(s), MovementId, AccX/Y/Z(g), GyroX/Y/Z(deg/s), AngleX/Y/Z(deg)
- 按 MovementId 连续段切组（值变化即切）；同一 Id 出现多次就产生多组
- 每组时间从 0 开始、单调递增：用原始时间戳的间隔，异常间隔用中位数兜底
- 组之间空一行
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = [
    "ProgramRuntime(s)", "MovementId",
    "AccX(g)", "AccY(g)", "AccZ(g)",
    "GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)",
    "AngleX(deg)", "AngleY(deg)", "AngleZ(deg)",
]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} 缺少列: {missing}\n实际列: {list(df.columns)}")
    return df[COLUMNS].copy()


def fix_time(t: np.ndarray) -> np.ndarray:
    """把时间戳整形成从 0 开始、严格递增的序列。"""
    t = np.asarray(t, dtype=np.float64)
    dt = np.diff(t)
    dt = dt[(dt > 1e-4) & (dt < 0.05)]
    fallback = float(np.median(dt)) if dt.size else 0.004
    out, prev = [0.0], 0.0
    for i in range(1, len(t)):
        step = t[i] - t[i - 1]
        if not (1e-4 < step < 0.05):
            step = fallback
        prev = prev + step
        out.append(prev)
    return np.asarray(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = load(Path(args.file))
    labels = df["MovementId"].to_numpy()
    # 连续段切组
    breaks = np.flatnonzero(np.diff(labels) != 0) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(df)]])

    rows_written, groups = 0, []
    with open(args.out, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(COLUMNS) + "\n")
        for gi, (a, b) in enumerate(zip(starts, ends)):
            block = df.iloc[a:b].copy()
            t = fix_time(block["ProgramRuntime(s)"].to_numpy())
            block["ProgramRuntime(s)"] = t
            values = block.to_numpy(dtype=np.float64)
            if gi:
                fh.write("\n")          # 组间空行
            for row in values:
                fh.write(",".join(f"{v:.6f}" for v in row) + "\n")
            rows_written += len(block)
            groups.append((int(labels[a]), len(block), float(t[-1])))

    print(f"[out] {args.out}: {len(groups)} 组 / {rows_written} 行")
    for i, (lab, n, dur) in enumerate(groups):
        print(f"  组{i+1:02d}  MovementId={lab}  {n} 行  {dur:.2f}s")


if __name__ == "__main__":
    main()
