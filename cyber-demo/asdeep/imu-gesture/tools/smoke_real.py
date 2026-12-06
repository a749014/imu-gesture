"""用真实录制文件端到端验证流式引擎：逐文件推流，打印触发结果与期望标签。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from imu_gesture.config import load_config  # noqa: E402
from imu_gesture.data import load_trials_from_file  # noqa: E402
from imu_gesture.engine import RecognitionEngine  # noqa: E402


def main() -> None:
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((ROOT / "runs").glob("*/model.pt"))[-1].parent
    files = sys.argv[2:]
    if not files:
        files = [
            "subj01_t001_swipe_up.csv", "subj01_t001_swipe_down.csv",
            "subj01_t001_circle_cw.csv", "subj01_t001_circle_ccw.csv",
            "subj01_t001_double_tap.csv", "subj02_t001_single_tap.csv",
            "subj02_t001_swipe_left.csv", "subj02_t001_swipe_right.csv",
            "subj03_t001_swipe_back_forth.csv",
        ]
    cfg = load_config(ROOT / "config" / "gestures.json")
    eng = RecognitionEngine(run, ROOT / "config" / "gestures.json")
    print(f"[smoke] run={run.name} gravity={eng.gravity} fs={eng.fs} W={eng.window} classes={eng.cfg.n_classes}")
    ok = 0
    for name in files:
        p = ROOT / "data" / "real" / name
        tr = load_trials_from_file(p, cfg)[0]
        eng.reset()
        fired = eng.push(tr.samples.astype(np.float64))
        hit = any(d.label == tr.label for d in fired)
        ok += hit
        detail = " ".join(f"{d.label}@{d.t:.2f}s({d.prob:.2f})" for d in fired)
        print(f"  {'OK ' if hit else 'MISS'} {name:34s} 期望={tr.label:12s} 触发=[{detail}]")
    print(f"[smoke] {ok}/{len(files)} 命中")


if __name__ == "__main__":
    main()
