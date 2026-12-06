import sys, glob
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file
from imu_gesture.engine import RecognitionEngine

root = Path(".").resolve()
cfg = load_config(root/"config/gestures.json")
run = Path(sys.argv[1])
eng = RecognitionEngine(run, root/"config/gestures.json")
files = sorted(glob.glob("data/real/*.csv"))
files = [f for f in files if "_index" not in f]
per_subj = defaultdict(lambda: [0,0]); per_cls = defaultdict(lambda: [0,0])
wrong = Counter()
for f in files:
    name = Path(f).name
    subj = name.split("_")[0]
    try:
        tr = load_trials_from_file(Path(f), cfg)[0]
    except Exception:
        continue
    eng.reset()
    fired = eng.push(tr.samples.astype(np.float64))
    hit = any(d.label == tr.label for d in fired)
    per_subj[subj][0] += hit; per_subj[subj][1] += 1
    per_cls[tr.label][0] += hit; per_cls[tr.label][1] += 1
    if not hit:
        wrong[(tr.label, tuple(sorted({d.label for d in fired})) or ("<无触发>",))] += 1
tot_h = sum(v[0] for v in per_subj.values()); tot_n = sum(v[1] for v in per_subj.values())
print(f"[stream] {tot_h}/{tot_n} = {tot_h/max(tot_n,1):.3f}")
for s in sorted(per_subj): h,n = per_subj[s]; print(f"  {s}: {h}/{n} = {h/n:.3f}")
print("按类:")
for c in sorted(per_cls): h,n = per_cls[c]; print(f"  {c:12s}: {h}/{n} = {h/n:.3f}")
print("漏检样例:", dict(list(wrong.items())[:8]))
