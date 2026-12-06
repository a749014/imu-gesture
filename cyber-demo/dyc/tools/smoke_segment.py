"""动作结束触发（segment-trigger）：等一段动作落回静息再看窗口，模拟真实使用。

思路：滑动 0.2 s 块算陀螺 RMS。RMS 起来 → 进入“动作中”，记开始；RMS 连续 hold 块
落回阈值以下 → 判动作结束，取“结尾对齐”的 400 点窗口送模型，置信够才触发。
"""
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from imu_gesture.config import load_config
from imu_gesture.engine import RecognitionEngine

TEST1 = Path(r"C:\Users\dyc\Desktop\test_1.csv")
RUNS = ["runs/a9-20261130-180852", "runs/a9-20261130-181016",
        "runs/a9-20261130-181233", "runs/a9-20261130-181743"]
G = 9.80665


class SegmentTrigger:
    def __init__(self, engine: RecognitionEngine, fs=200.0, win=400, block=40,
                 on_rms=0.18, off_rms=0.10, hold=2, min_blocks=2, conf=0.30):
        self.eng, self.fs, self.win, self.block = engine, fs, win, block
        self.on, self.off, self.hold = on_rms, off_rms, hold
        self.min_blocks, self.conf = min_blocks, conf
        self.buf = deque(maxlen=win + 8 * block)
        self.rows = deque(maxlen=block)
        self.state = "idle"
        self.quiet = 0
        self.motion_blocks = 0
        self.best = None          # 动作期间的最高置信结果
        self.last_label = None

    def _rms(self):
        g = np.array([r[3:6] for r in self.rows])
        return float(np.sqrt(np.mean(g ** 2)))

    def push(self, row):
        r0 = np.asarray(row, float)
        self.buf.append(r0)
        self.rows.append(r0)
        if len(self.rows) < self.block:
            return None
        rms = self._rms()
        if self.state == "idle":
            if rms > self.on:
                self.state, self.quiet, self.motion_blocks = "motion", 0, 0
                self.seg = list(self.buf)[-2 * self.block:]     # 带上起手前的一点上下文
            return None
        self.seg.append(r0)
        self.motion_blocks += 1
        if rms < self.off:
            self.quiet += 1
        else:
            self.quiet = 0
        if self.quiet >= self.hold and self.motion_blocks >= self.min_blocks:
            seg = np.asarray(self.seg[-self.win - 2 * self.block:], float)
            # 动作段重采样铺满整窗（与训练口径一致）
            idx = np.linspace(0, len(seg) - 1, self.win)
            seg = np.stack([np.interp(idx, np.arange(len(seg)), seg[:, c]) for c in range(seg.shape[1])], axis=1)
            p = self.eng.classify(seg.astype(np.float32))
            self.state, self.quiet, self.motion_blocks = "idle", 0, 0
            arg = int(p.argmax())
            label = self.eng.cfg.gestures[arg].label
            if label == "无动作" or float(p[arg]) < self.conf:
                return None
            if self.last_label != label:      # 简单去重：同一标签不重复触发
                self.last_label = label
                return label, float(p[arg])
        return None


def trials():
    df = pd.read_csv(TEST1)
    df = df[pd.to_numeric(df["MovementId"], errors="coerce").notna()].reset_index(drop=True)
    out, i, n = [], 0, len(df)
    while i < n:
        mid = int(df["MovementId"].iloc[i])
        j = i
        while j < n and int(df["MovementId"].iloc[j]) == mid:
            j += 1
        k = max(1, int(round((j - i) / 400)))
        edges = np.linspace(i, j, k + 1).round().astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            out.append((mid, df.iloc[a:b]))
        i = j
    return out


cfg = load_config(ROOT / "config" / "gestures.json")
names = [g.label for g in cfg.gestures]
PAD = 200

for conf in (0.25,):
    eng = RecognitionEngine([str(ROOT / r) for r in RUNS])
    trig = SegmentTrigger(eng, fs=200.0, conf=conf)
    ok, fired = 0, 0
    rows = []
    for mid, sub in trials():
        trig.last_label = None
        acc = sub[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(np.float64) * G
        gyr = np.deg2rad(sub[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(np.float64))
        ang = sub[["AngleX(deg)", "AngleY(deg)", "AngleZ(deg)"]].to_numpy(np.float64)
        body = np.hstack([acc, gyr, ang])
        still = np.tile(np.array([0.0, 0.0, G, 0.0, 0.0, 0.0] + list(ang[0])), (PAD, 1))
        stream = np.vstack([still, body, still])
        got = []
        for t, r in enumerate(stream):
            out = trig.push(r)
            if out and PAD <= t < PAD + len(body) + 200:
                got.append(out[0])
        pred = got[0] if got else "（未触发）"
        true = names[mid - 1]
        hit = pred == true
        ok += int(hit)
        fired += int(bool(got))
        rows.append((true, pred, hit, len(got)))
    print(f"[结束触发 conf={conf}] 触发 {fired}/20，命中 {ok}/20（{ok/20:.0%}）")
    for r in rows:
        print(f"   {r[0]:6s} -> {r[1]:8s} {'OK' if r[2] else 'X'} ({r[3]}次)")


