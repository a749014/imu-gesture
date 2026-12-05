import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file
from imu_gesture.engine import RecognitionEngine

root = Path(".").resolve()
cfg = load_config(root/"config/gestures.json")
eng = RecognitionEngine(root/"runs/20261106-002746", root/"config/gestures.json")
tr = load_trials_from_file(root/"data/real/subj01_t001_double_tap.csv", cfg)[0]
x = tr.samples.astype(np.float64)
print("n=", len(x), "fs=", round(tr.fs), "dur=", round(len(x)/tr.fs,2))
eng.reset(); eng.push(x[:100]); print("gravity after probe:", eng.gravity)
# 逐窗口看概率（跳过门控）
Ps=[]
for i in range(0, len(x)-255, 40):
    w = x[i:i+256]
    Ps.append(eng.classify(w))
P=np.array(Ps)
print("windows:", len(P))
print("max per class:", dict(zip([g.label for g in cfg.gestures], np.round(P.max(0),2))))
print("argmax:", [cfg.gestures[i].label for i in P.argmax(1)])
print("acc std per window:", [round(float(x[i:i+256,:3].std()),3) for i in range(0,len(x)-255,40)])
print("gyro std per window:", [round(float(x[i:i+256,3:].std()),2) for i in range(0,len(x)-255,40)])
