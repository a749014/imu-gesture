"""测试 /api/live 实时接口：把真实 trial 分块按流式喂给服务端，打印识别过程。

用法：
    python -m tools.test_live --port 8766 [--file data/real/subj01_t001_swipe_left.csv] [--fs 250]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np

from imu_gesture.config import load_config
from imu_gesture.data import load_trials_from_file


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--file", default="data/real/subj01_t001_swipe_left.csv")
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--fs", type=float, default=0.0, help="模拟设备采样率（0=用文件真实采样率）")
    ap.add_argument("--real-time", action="store_true", help="按真实时间节奏发送")
    args = ap.parse_args()

    cfg = load_config("config/gestures.json")
    trials = load_trials_from_file(Path(args.file), cfg)
    if not trials:
        raise SystemExit("文件里没有可用的 trial")
    tr = trials[0]
    samples = tr.samples.astype(np.float64)
    fs = args.fs or tr.fs
    print(f"[test] {Path(args.file).name}: {len(samples)} 样本, 文件 fs={tr.fs:.1f}, 发送 fs={fs:.1f}")

    post(f"http://127.0.0.1:{args.port}/api/live/reset", {})
    ts = 0.0
    last_probs = None
    for i in range(0, len(samples), args.chunk):
        chunk = samples[i:i + args.chunk]
        times = [ts + k / fs * 1000.0 for k in range(len(chunk))]
        ts = times[-1]
        t0 = time.perf_counter()
        res = post(
            f"http://127.0.0.1:{args.port}/api/live",
            {"samples": chunk.tolist(), "times": times, "fs": fs},
        )
        dt = (time.perf_counter() - t0) * 1000
        probs = res.get("probs")
        top = res.get("top3") or []
        line = "  ".join(f"{name}:{p:.2f}" for name, p in top)
        dets = res.get("detections") or []
        det = ", ".join(f"触发 {d['label']} {d['prob']:.2f}" for d in dets)
        print(f"[{i + len(chunk):4d}] n={res.get('n')} {dt:6.1f}ms 填窗={res.get('window')} {line} {det}")
        last_probs = probs
        if args.real_time:
            time.sleep(len(chunk) / fs)

    print(f"[test] 结束，最后概率最高: {max(last_probs) if last_probs else None}")
    # 静止数据应该不触发
    post(f"http://127.0.0.1:{args.port}/api/live/reset", {})
    idle = np.zeros((400, 6), dtype=np.float64)
    idle[:, 2] = 9.80665  # 只有重力
    res = post(f"http://127.0.0.1:{args.port}/api/live",
               {"samples": idle.tolist(), "times": [k * 5.0 for k in range(400)], "fs": 200})
    print(f"[idle] detections={len(res.get('detections') or [])} top3={res.get('top3')}")


if __name__ == "__main__":
    main()
