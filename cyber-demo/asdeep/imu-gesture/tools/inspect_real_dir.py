"""统计 data/real 下真实数据的分布：被试、类别、文件名标签与 MovementId 的对应关系。"""
from __future__ import annotations

import collections
import re
from pathlib import Path

import pandas as pd

root = Path("data/real")
rows = []
for p in sorted(root.glob("*.csv")):
    m = re.match(r"(subj\d+)_t(\d+)_(.+)\.csv$", p.name)
    if not m:
        print("skip", p.name)
        continue
    subj, trial, label = m.group(1), m.group(2), m.group(3)
    df = pd.read_csv(p, encoding="utf-8-sig")
    mid = int(df["MovementId"].iloc[0])
    t = df["ProgramRuntime(s)"].to_numpy()
    dur = float(t[-1])
    dt = float(pd.Series(t).diff().median())
    rows.append((subj, trial, label, mid, len(df), dur, 1.0 / dt if dt else 0))

df = pd.DataFrame(rows, columns=["subj", "trial", "label", "mid", "n", "dur", "fs"])
print(f"文件数 {len(df)}   被试 {df.subj.nunique()}   类别 {df.label.nunique()}")
print(f"时长: min={df.dur.min():.2f}s  中位={df.dur.median():.2f}s  max={df.dur.max():.2f}s")
print(f"采样率: min={df.fs.min():.1f}  中位={df.fs.median():.1f}  max={df.fs.max():.1f}")
print(f"行数: min={df.n.min()}  中位={df.n.median():.0f}  max={df.n.max()}")
print("\n每类样本数:")
for label, cnt in df.label.value_counts().items():
    print(f"  {label:<18} {cnt}")
print("\n每名被试样本数:")
print(df.subj.value_counts().sort_index().to_string())
print("\n文件名标签 × MovementId 交叉表:")
print(pd.crosstab(df.label, df.mid))
print("\n每类的 MovementId 是否唯一:")
for label, g in df.groupby("label"):
    ids = sorted(g.mid.unique())
    print(f"  {label:<18} {ids}")
