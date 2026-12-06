import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from imu_gesture.config import load_config
from imu_gesture.data import discover_trials

cfg = load_config(Path("config/gestures.json"))
trials = discover_trials("data/real", cfg)
g = [t for t in trials if t.gravity_applied]
print("trials:", len(trials), "gravity_applied:", len(g))
if g:
    from collections import Counter
    print(Counter(t.source.split("\\")[-1].split("_")[0] for t in g))
