import sys
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path, encoding="utf-8-sig")
print("rows", len(df), "cols", len(df.columns))
print(list(df.columns))
gyro_cols = [c for c in df.columns if "Gyro" in c]
mv = df["MovementId"]
print("MovementId counts:")
print(mv.value_counts().sort_index().to_string())
t = df["ProgramRuntime(s)"].to_numpy(float)
dt = np.diff(t)
dt = dt[(dt > 0) & (dt < 1)]
print("fs median", round(1 / np.median(dt), 1), "Hz")
for k, g in df.groupby("MovementId"):
    tt = g["ProgramRuntime(s)"].to_numpy(float)
    peak = float(g[gyro_cols].abs().max().max())
    print(f"  id={k} n={len(g)} dur={tt.max()-tt.min():.2f}s gyro_peak={peak:.0f}")
