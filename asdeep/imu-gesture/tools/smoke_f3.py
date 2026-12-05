"""用 data/windows_v2 里的真实 2 秒窗口逐个测 /api/live（替换模型后的冒烟）。

用法：python -X utf8 -m tools.smoke_f3 --port 8766 [--per-class 3]
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def load_win(path: Path) -> np.ndarray:
    df = pd.read_csv(path)
    acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
    gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180.0
    return np.hstack([acc, gyro])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--dir", default="data/windows_v2")
    ap.add_argument("--per-class", type=int, default=3)
    args = ap.parse_args()

    files = sorted(Path(args.dir).glob("*.csv"))
    by_cls: dict[int, list[Path]] = {}
    for f in files:
        mid = int(f.stem.split("_m")[-1])
        by_cls.setdefault(mid, []).append(f)

    labels = json.load(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/gestures", timeout=10))["gestures"]
    ok = 0
    total = 0
    for mid in sorted(by_cls):
        picks = by_cls[mid][: args.per_class]
        hits = []
        for p in picks:
            samples = load_win(p)
            # 真机是连续流：窗口满了以后动作还在继续，才能凑够 stable_windows 次推理。
            # 这里把最后 100 个样本再发一遍，模拟“动作还在持续”。
            stream = np.vstack([samples, samples[-100:]])
            post(f"http://127.0.0.1:{args.port}/api/live/reset", {})
            dets = []
            for i in range(0, len(stream), 100):
                chunk = stream[i:i + 100]
                times = [i * 1000.0 / 200.0 + k * 1000.0 / 200.0 for k in range(len(chunk))]
                res = post(f"http://127.0.0.1:{args.port}/api/live",
                           {"samples": chunk.tolist(), "times": times, "fs": 200})
                dets += res.get("detections") or []
            got = [d["label"] for d in dets]
            want = labels[mid - 1]["label"]
            is_idle = (mid == 10)
            hit = (len(dets) == 0) if is_idle else (want in got)
            ok += int(hit)
            total += 1
            if is_idle:
                hits.append("✓(未触发)" if hit else f"✗(误触发 {got})")
            else:
                hits.append("✓" if hit else f"✗(得到 {got or '无'})")
        print(f"  {mid:2d}. {labels[mid - 1]['label']:<6} {' '.join(hits)}")
    print(f"\n[smoke] {ok}/{total} 个窗口判定正确（{ok / total:.0%}）")


if __name__ == "__main__":
    main()
