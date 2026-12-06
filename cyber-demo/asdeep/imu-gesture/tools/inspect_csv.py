"""快速体检一个维特 IMU 导出的 CSV：采样率、单位、标签分布、是否连续录制。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(path: str) -> None:
    p = Path(path)
    df = None
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            df = pd.read_csv(p, encoding=enc)
            print(f"encoding={enc}")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise SystemExit("无法解码")

    print(f"file={p.name}  shape={df.shape}")
    print("columns:", list(df.columns))
    print("\nhead:")
    print(df.head(3).to_string())
    print("\ndtypes:")
    print(df.dtypes.to_string())

    # 采样率
    for col in ("ProgramRuntime(s)", "Timestamp"):
        if col in df.columns:
            if col == "Timestamp":
                try:
                    t = pd.to_datetime(df[col])
                    dt = t.diff().dt.total_seconds().dropna()
                except Exception:
                    continue
            else:
                t = pd.to_numeric(df[col], errors="coerce")
                dt = t.diff().dropna()
            dt = dt[(dt > 0) & (dt < 5)]
            if len(dt):
                print(f"\n[{col}] median dt = {dt.median():.5f}s -> fs ≈ {1 / dt.median():.1f} Hz; "
                      f"dt min={dt.min():.5f} max={dt.max():.5f}")
                print(f" 总时长 ≈ {float(t.iloc[-1] - t.iloc[0]) if col != 'Timestamp' else dt.sum():.1f}s")

    for col in ("AccX(g)", "AccY(g)", "AccZ(g)", "GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            print(f"{col:<16s} min={s.min():8.3f} max={s.max():8.3f} mean={s.mean():8.3f} nan={s.isna().sum()}")

    for col in ("MovementId", "DeviceName", "MacAddress"):
        if col in df.columns:
            vc = df[col].value_counts(dropna=False)
            print(f"\n[{col}] unique={len(vc)}")
            print(vc.head(12).to_string())

    # 是否按 MovementId 分段连续
    if "MovementId" in df.columns:
        mv = pd.to_numeric(df["MovementId"], errors="coerce").fillna(-1).to_numpy()
        changes = np.where(np.diff(mv) != 0)[0] + 1
        segs = np.split(np.arange(len(mv)), changes)
        print(f"\n连续段数: {len(segs)}")
        for seg in segs[:20]:
            print(f"  id={mv[seg[0]]:.0f}  rows={len(seg)}  "
                  f"t=[{pd.to_numeric(df['ProgramRuntime(s)'].iloc[seg[0]], errors='coerce'):.2f}, "
                  f"{pd.to_numeric(df['ProgramRuntime(s)'].iloc[seg[-1]], errors='coerce'):.2f}]")


if __name__ == "__main__":
    main(sys.argv[1])
