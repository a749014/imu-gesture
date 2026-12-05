"""端到端：模拟网页把"含重力加速度 + 设备角度"的样本 POST 到 /api/live，看识别结果。"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8770"


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def main() -> None:
    names = {1: "向上滑", 2: "向下滑", 3: "顺时针画圈", 4: "逆时针画圈", 5: "双击",
             6: "单击", 7: "向左滑", 8: "向右滑", 9: "连续左右滑", 10: "无动作"}
    files = sorted(Path("data/windows_v2").glob("*.csv"))
    rng = np.random.default_rng(7)
    pick = []
    for mid in names:
        cands = [f for f in files if int(f.stem.split("_m")[-1]) == mid]
        pick += list(rng.choice(cands, 3, replace=False))

    ok = 0
    for f in pick:
        mid = int(f.stem.split("_m")[-1])
        df = pd.read_csv(f)
        lin = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
        gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180
        roll, pitch = np.deg2rad(rng.uniform(-40, 40)), np.deg2rad(rng.uniform(-40, 40))
        gb = G * np.array([-np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)])
        raw = np.hstack([lin + gb, gyro])
        ang = np.degrees(np.tile([roll, pitch, 0.0], (len(raw), 1)))
        # 动作“还在继续”：把最后 100 个样本再发一遍，凑够两次推理
        raw = np.vstack([raw, raw[-100:]])
        ang = np.vstack([ang, ang[-100:]])
        times = (np.arange(len(raw)) * 1000.0 / 200.0)

        post("/api/live/reset", {})
        dets, labels = [], []
        for i in range(0, len(raw), 120):
            r = post("/api/live", {"samples": raw[i:i + 120].tolist(), "angles": ang[i:i + 120].tolist(),
                                   "times": times[i:i + 120].tolist(), "fs": 200, "sens": 1.2})
            dets += r.get("detections") or []
            labels = r.get("labels") or labels

        want = names[mid]
        got = [d["label"] for d in dets]
        hit = want in got
        ok += int(hit)
        print(f"{f.name:<28} 期望 {want:<6} 触发 {got if got else '（无）'}  "
              f"{'OK' if hit else 'MISS'}")
    print(f"\n命中 {ok}/{len(pick)} = {ok / len(pick):.0%}")


if __name__ == "__main__":
    main()
