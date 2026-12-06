"""诊断：把真实段逐窗口喂给引擎，看 EMA 预测分布。"""
import sys
from pathlib import Path

import numpy as np

import imu_gesture.serve as S
from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file
from imu_gesture.engine import RecognitionEngine

ROOT = Path(__file__).resolve().parents[1]
path = Path(sys.argv[1])
run = S.find_latest_run(ROOT / "runs")
cfg = load_config(ROOT / "config" / "gestures.json")
print("run:", run.name)
trials = load_trials_from_file(path, cfg, gravity=False)
print("segments:", [(len(t.samples), t.label, round(t.fs)) for t in trials])

for ti, t in enumerate(trials):
    eng = RecognitionEngine(run, ROOT / "config" / "gestures.json")
    rows = []
    for i in range(0, len(t.samples), 10):
        dets = eng.push(t.samples[i : i + 10])
        if eng.last_probs is not None:
            rows.append((int(eng.probs_ema.argmax()), float(eng.probs_ema.max()), len(dets)))
    if not rows:
        print(f"[seg{ti}] no complete window")
        continue
    top: dict[int, list] = {}
    for k, p, _ in rows:
        top.setdefault(k, []).append(p)
    print(f"[seg{ti}] windows={len(rows)} fired={sum(r[2] for r in rows)}")
    for k, ps in sorted(top.items(), key=lambda kv: -len(kv[1])):
        print(f"   {cfg.gestures[k].label:<7s} n={len(ps):3d} mean={np.mean(ps):.2f}")
