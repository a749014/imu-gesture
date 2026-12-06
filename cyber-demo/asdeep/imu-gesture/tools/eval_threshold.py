import sys, glob
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file
from imu_gesture.engine import RecognitionEngine

root = Path(".").resolve()
cfg = load_config(root/"config/gestures.json")
eng = RecognitionEngine(Path(sys.argv[1]), root/"config/gestures.json")
W, S = 256, 40
files = [f for f in sorted(glob.glob("data/real/*.csv")) if "_index" not in f]
for tau in (0.5, 0.6, 0.7, 0.8):
    hit = fp = tot = 0
    per_cls = Counter(); per_cls_n = Counter()
    for f in files:
        try: tr = load_trials_from_file(Path(f), cfg)[0]
        except Exception: continue
        x = tr.samples.astype(np.float64)
        eng.reset(); eng.push(x[:100])
        ytrue = [g.label for g in cfg.gestures].index(tr.label) if tr.label in [g.label for g in cfg.gestures] else -1
        ok = False
        for i in range(0, len(x)-W+1, S):
            w = x[i:i+W]
            if w[:,:3].std() < 0.15 and w[:,3:].std() < 2.0: continue
            p = eng.classify(w); a = int(p.argmax())
            if p[a] >= tau and a == ytrue: ok = True
            elif p[a] >= tau and a != ytrue: fp += 1
        tot += 1; hit += ok
        per_cls[tr.label] += ok; per_cls_n[tr.label] += 1
    print(f"tau={tau}: file-hit {hit}/{tot}={hit/tot:.3f}  false-fires {fp}  (窗口总数≈{tot})")
    if tau == 0.7:
        for c in sorted(per_cls_n): print(f"    {c:12s}: {per_cls[c]}/{per_cls_n[c]} = {per_cls[c]/per_cls_n[c]:.2f}")
