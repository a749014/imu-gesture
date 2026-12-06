"""验证「蓝牙原始 int16 → 页面换算 → 服务端」这条链路是否和训练数据一致。

做法：拿一条训练用的 2 秒窗口（已经去过重力、单位 m/s² / rad/s），
按页面里的换算公式反推成 int16 raw，再按页面的公式正推回物理量，
POST 给 /api/live，看识别结果是否还是原来的标签。
"""
import glob
import json
import math
import urllib.request

import numpy as np
import pandas as pd

BASE = "http://127.0.0.1:8766"
ACC_G = 9.80665
DEG2RAD = math.pi / 180

# 页面上的换算：ar = 量程(16 g)/32768*9.80665，gr = 量程(2000 °/s)/32768*π/180
AR = 16 / 32768 * ACC_G
GR = 2000 / 32768 * DEG2RAD


def post(path, obj):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=20).read())


def load(path):
    df = pd.read_csv(path)
    acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy() * ACC_G
    gy = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy() * DEG2RAD
    return np.concatenate([acc, gy], axis=1)


def render(arr, gravity=False):
    """模拟设备：物理量 -> int16 raw -> 页面的 scaled() -> 服务端收到的数组。"""
    if gravity:
        arr = arr.copy()
        arr[:, 2] += ACC_G  # 设备输出含重力，竖直向下
    raw = np.empty_like(arr)
    raw[:, :3] = np.round(arr[:, :3] / AR)
    raw[:, 3:] = np.round(arr[:, 3:] / GR)
    raw = np.clip(raw, -32768, 32767)
    out = np.empty_like(raw)
    out[:, :3] = raw[:, :3] * AR
    out[:, 3:] = raw[:, 3:] * GR
    return out


def probe(tag, arr):
    post("/api/live/reset", {})
    big = np.concatenate([arr, arr], axis=0)
    t = np.arange(len(big)) * 5.0 / 1000.0
    r = post("/api/live", {"samples": big.tolist(), "times": t.tolist(), "fs": 200, "sens": 1.2})
    top = r["top3"][0] if r["top3"] else ("-", 0)
    print(f"{tag:34s} top1={top[0]} {top[1]:.2f}  det={[d['label'] for d in r['detections']]}")


if __name__ == "__main__":
    for pat, name in [("*m1.csv", "向上滑"), ("*m5.csv", "双击"), ("*m10.csv", "无动作")]:
        f = sorted(glob.glob("data/windows_v1/" + pat))[0]
        w = load(f)
        probe(f"{name} 理想物理量(无重力)", w)
        probe(f"{name} 模拟设备(含重力)", render(w, gravity=True))
