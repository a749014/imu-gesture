"""探针：按不同幅度/灵敏度喂窗口，看触发情况。"""
import glob
import json
import urllib.request

import numpy as np
import pandas as pd

BASE = "http://127.0.0.1:8766"


def post(path, obj):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def win(path, scale=1.0):
    df = pd.read_csv(path)
    acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy() * 9.80665 * scale
    gy = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy() * np.pi / 180 * scale
    return np.concatenate([acc, gy], axis=1)


def run(tag, arr, sens):
    post("/api/live/reset", {})
    big = np.concatenate([arr, arr], axis=0)
    t = np.arange(len(big)) * 5.0 / 1000.0
    r = post("/api/live", {"samples": big.tolist(), "times": t.tolist(), "fs": 200, "sens": sens})
    top = r["top3"][0] if r["top3"] else ("-", 0)
    print(f"{tag:28s} sens={sens:<4} top1={top[0]} {top[1]:.2f}  det={[d['label'] for d in r['detections']]}")


if __name__ == "__main__":
    f1 = sorted(glob.glob("data/windows_v1/*m1.csv"))[0]
    f10 = sorted(glob.glob("data/windows_v1/*m10.csv"))[0]
    base = win(f1)
    for scale in (1.0, 0.5, 0.3):
        for sens in (1.0, 1.6):
            run(f"上滑 幅度{int(scale*100)}%", base * scale, sens)
    run("无动作", win(f10), 1.6)
