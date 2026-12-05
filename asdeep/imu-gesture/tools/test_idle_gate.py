"""验证“悬停/静止”判据：静得只剩噪声 → 必须判无动作；真手势 → 必须仍能触发。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from imu_gesture.engine import RecognitionEngine

G = 9.80665
RUN = "runs/20261120-131814"
NAMES = {1: "向上滑", 2: "向下滑", 3: "顺时针画圈", 4: "逆时针画圈", 5: "双击",
         6: "单击", 7: "向左滑", 8: "向右滑", 9: "连续左右滑", 10: "无动作"}


def feed(eng: RecognitionEngine, raw: np.ndarray) -> list[str]:
    out: list[str] = []
    for i in range(0, len(raw), 100):
        out += [d.label for d in eng.push(raw[i:i + 100], gravity_removed=True)]
    return out


def main() -> None:
    eng = RecognitionEngine(RUN)
    rng = np.random.default_rng(3)

    print("== 悬停模拟（陀螺仪≈静止，加速度含 1.9 m/s² 残差噪声）==")
    for sigma in (0.3, 0.8, 1.9, 3.0):
        eng.reset()
        n = 400
        gyro = rng.normal(0, 0.03, (n, 3))                      # 真静止：陀螺仪只剩噪声
        acc_noise = rng.normal(0, sigma, (n, 3))                # 最坏情况：重力没减干净
        raw = np.hstack([acc_noise, gyro])
        raw = np.vstack([raw, raw[-100:]])
        dets = feed(eng, raw)
        top = eng.topk(1)
        print(f"  残差 σ={sigma:<4} 触发 {dets if dets else '（无）':<12} 判定 {top[0][0] if top else '—'}")

    print("\n== 真手势（应全部触发）==")
    files = sorted(Path("data/windows_v2").glob("*.csv"))
    ok = tot = 0
    for mid in range(1, 10):
        cands = [f for f in files if int(f.stem.split("_m")[-1]) == mid][:3]
        for f in cands:
            eng.reset()
            df = pd.read_csv(f)
            lin = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
            gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180
            raw = np.hstack([lin, gyro])
            raw = np.vstack([raw, raw[-100:]])
            dets = feed(eng, raw)
            tot += 1
            ok += int(NAMES[mid] in dets)
    print(f"  真手势触发命中 {ok}/{tot}")


if __name__ == "__main__":
    main()
