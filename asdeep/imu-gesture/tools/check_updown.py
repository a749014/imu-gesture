"""检查每名被试的上下滑在原始轴向上的统计差异，判断 S03 是否握持方向不同。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from imu_gesture.config import load_config
from imu_gesture.data import discover_trials

cfg = load_config("config/gestures.json")
trials = discover_trials("data/real", cfg, gravity=None)

rows = {}
for t in trials:
    if t.label not in ("向上滑", "向下滑"):
        continue
    s = t.samples
    rows.setdefault((t.subject, t.label), []).append(s)

print("被试  手势    n   ax_mean  ay_mean  az_mean   gx_mean  gy_mean  gz_mean  |a|max")
for (subj, lab), segs in sorted(rows.items()):
    a = np.concatenate(segs)
    acc, gyro = a[:, :3], a[:, 3:]
    print(f"{subj}  {lab:<6} {len(segs):3d}  {acc[:,0].mean():8.2f} {acc[:,1].mean():8.2f} "
          f"{acc[:,2].mean():8.2f}  {gyro[:,0].mean():8.3f} {gyro[:,1].mean():8.3f} "
          f"{gyro[:,2].mean():8.3f}  {np.linalg.norm(acc,axis=1).max():6.2f}")
