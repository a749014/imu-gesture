"""端到端冒烟测试：合成每个手势 → 流式引擎识别 → 打印触发结果。

用法：
    python tools/smoke_test.py [runs/xxx]      # 默认取最新的六通道模型

注意：合成数据只在"合成数据训出的模型"上才有意义；用真实数据训出的模型测合成手势
必然大面积 MISS（分布不同），这是预期的。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from imu_gesture.config import load_config  # noqa: E402
from imu_gesture.engine import RecognitionEngine  # noqa: E402
from imu_gesture.serve import find_latest_run  # noqa: E402
from imu_gesture.synthetic import synth_trial  # noqa: E402


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    run_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else find_latest_run(root / "runs")
    if run_dir is None:
        print("没有找到可用于流式识别的六通道模型，先运行 train.py")
        return 1
    cfg = load_config(root / "config" / "gestures.json")
    engine = RecognitionEngine(run_dir, root / "config" / "gestures.json")
    model_labels = {g.label for g in engine.cfg.gestures}
    print(f"[smoke] run={run_dir.name} 类别={engine.cfg.n_classes}")

    rng = np.random.default_rng(11)
    ok = total = 0
    for g in cfg.gestures:
        if g.label not in model_labels:
            print(f"{g.label:<6s} -> 跳过（该模型没有这一类）")
            continue
        samples, _ = synth_trial(g.name, int(engine.fs), rng)
        engine.reset()
        dets = []
        for i in range(0, len(samples), 10):
            dets.extend(engine.push(samples[i : i + 10]))
        labels = [d.label for d in dets]
        if g.is_idle:
            hit = len(labels) == 0
            note = "OK (静止未触发)" if hit else "FALSE FIRE"
        else:
            hit = g.label in labels
            note = "OK" if hit else "MISS"
        ok += int(hit)
        total += 1
        print(f"{g.label:<6s} -> {labels}   {note}")

    print(f"\n{ok}/{total} 个类别行为正确")
    return 0 if ok == total else 2


if __name__ == "__main__":
    sys.exit(main())
