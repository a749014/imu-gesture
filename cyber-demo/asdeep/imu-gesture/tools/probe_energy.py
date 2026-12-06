"""各类手势的角速度/加速度能量分布，用来定"静止"判据阈值。"""
from pathlib import Path

import numpy as np
import pandas as pd

G = 9.80665
NAMES = {1: "上滑", 2: "下滑", 3: "顺", 4: "逆", 5: "双", 6: "单", 7: "左", 8: "右", 9: "来回", 10: "无动作"}


def main() -> None:
    rows: dict[int, list[tuple[float, float, float]]] = {}
    for f in sorted(Path("data/windows_v2").glob("*.csv")):
        mid = int(f.stem.split("_m")[-1])
        d = pd.read_csv(f)
        acc = d[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(float) * G
        gy = d[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(float) * np.pi / 180
        rows.setdefault(mid, []).append(
            (float(np.sqrt((gy ** 2).mean())), float(np.abs(gy).max()), float(np.sqrt((acc ** 2).mean())))
        )
    print(f"{'类':<7}{'gyroRMS中位':>12}{'gyroRMS95%':>12}{'gyro峰值中位':>14}{'accRMS中位':>12}")
    for mid in sorted(rows):
        a = np.array(rows[mid])
        print(f"{NAMES[mid]:<7}{np.median(a[:, 0]):>12.3f}{np.percentile(a[:, 0], 95):>12.3f}"
              f"{np.median(a[:, 1]):>14.1f}{np.median(a[:, 2]):>12.3f}")


if __name__ == "__main__":
    main()
