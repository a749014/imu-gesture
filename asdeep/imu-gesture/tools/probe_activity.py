"""统计真实静止段 / 合成手势段的"活动量"，用于设计运动门控阈值。"""
import sys
from pathlib import Path

import numpy as np

from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file
from imu_gesture.orientation import GravityRemover
from imu_gesture.synthetic import synth_trial

ROOT = Path(__file__).resolve().parents[1]
cfg = load_config(ROOT / "config" / "gestures.json")
W, S = cfg.window_size, cfg.stride


def activity(samples: np.ndarray, fs: float):
    gr = GravityRemover(fs, accel_unit="g")
    lin = []
    for row in samples:
        lin.append(gr.update(row[:3], row[3:]))
    lin = np.asarray(lin)
    poses = []
    for start in range(0, len(samples) - W + 1, S):
        a = np.abs(lin[start : start + W]).max()
        g = np.abs(samples[start : start + W, 3:]).max()
        poses.append((a, g))
    return np.array(poses) if poses else np.zeros((0, 2))


path = Path(sys.argv[1])
print("== 真实文件 ==")
for t in load_trials_from_file(path, cfg):
    act = activity(t.samples, t.fs)
    if len(act):
        print(f" seg {len(t.samples):4d} samples  max|lin_a| p50={np.median(act[:,0]):.3f} "
              f"p95={np.percentile(act[:,0],95):.3f}  max|gyro| p50={np.median(act[:,1]):.1f} "
              f"p95={np.percentile(act[:,1],95):.1f}")
    else:
        print(f" seg {len(t.samples):4d} samples  窗口不足")

print("== 合成 ==")
rng = np.random.default_rng(0)
for name in ["idle", "tap1", "tap2", "swipe_left", "swipe_right", "circle_cw", "circle_ccw"]:
    vals = []
    for _ in range(6):
        s, _ = synth_trial(name, int(cfg.sample_rate), rng)
        act = activity(s, cfg.sample_rate)
        if len(act):
            vals.append(act.max(axis=0))
    v = np.array(vals)
    print(f" {name:<12s} max|lin_a| p50={np.median(v[:,0]):.3f} min={v[:,0].min():.3f} "
          f" max|gyro| p50={np.median(v[:,1]):.1f} min={v[:,1].min():.1f}")
