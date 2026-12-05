"""验证"用设备角度减重力"这条路：把线性加速度加回重力，再用角度减掉，看能否还原。

同时模拟服务端 /api/live 收到 {samples(含重力), angles} 时的处理，确认识别正确。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from imu_gesture.serve import _remove_gravity_by_angle
from imu_gesture.engine import RecognitionEngine

G = 9.80665
RUN = "runs/20261120-131814"


def main() -> None:
    rng = np.random.default_rng(0)
    eng = RecognitionEngine(RUN)
    files = sorted(Path("data/windows_v2").glob("*.csv"))
    pick = rng.choice(len(files), 60, replace=False)
    err, n, ok = [], 0, 0
    for i in pick:
        f = files[int(i)]
        mid = int(f.stem.split("_m")[-1])
        df = pd.read_csv(f)
        lin = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
        gyro = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180

        roll = np.deg2rad(rng.uniform(-40, 40))
        pitch = np.deg2rad(rng.uniform(-40, 40))
        g_body = G * np.array([-np.sin(pitch), np.sin(roll) * np.cos(pitch), np.cos(roll) * np.cos(pitch)])
        raw = np.hstack([lin + g_body, gyro])                       # 设备原始输出（含重力）
        ang = np.degrees([[roll, pitch, 0.0]] * len(raw))           # 设备上报角度
        fixed = _remove_gravity_by_angle(raw, ang)                  # 服务端减重力
        err.append(np.abs(fixed[:, :3] - lin).mean())
        n += 1
        # 识别验证：整窗直接分类
        pr = eng.classify(fixed.astype(np.float32))
        ok += int(int(pr.argmax()) == mid - 1)

    print(f"重力还原误差 |Δlin| 均值 {np.mean(err):.5f} m/s²（应≈0）")
    print(f"用角度减重力后逐窗分类正确 {ok}/{n} = {ok / n:.1%}")


if __name__ == "__main__":
    main()
