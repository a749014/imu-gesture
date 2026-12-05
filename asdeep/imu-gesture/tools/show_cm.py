import json
import numpy as np
from pathlib import Path

run = sorted(Path("runs").glob("2026*"))[-1]
cm = np.frombuffer((run / "confusion_matrix.npy").read_bytes(), dtype=np.int64)
k = int(round(np.sqrt(len(cm))))
cm = cm.reshape(k, k)
names = ["上滑", "下滑", "顺时", "逆时", "双击", "单击", "左滑", "右滑", "来回"]
print(f"{run.name}  行=真实 列=预测")
print("        " + "".join(f"{n:>6}" for n in names) + "   合计")
for i, n in enumerate(names):
    print(f"{n:>6}  " + "".join(f"{v:>6d}" for v in cm[i]) + f"{cm[i].sum():>7d}")
