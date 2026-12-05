"""找出正确的姿态约定：哪种旋转方向 + 校正增益能把含重力数据还原成真实线性加速度。"""
import glob

import numpy as np
import pandas as pd

import imu_gesture.orientation as O

ACC_G, D2R = 9.80665, np.pi / 180


def load(path):
    df = pd.read_csv(path)
    acc = df[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy() * ACC_G
    gy = df[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy() * D2R
    return acc, gy


class Variant:
    def __init__(self, transpose=False, kp=0.0):
        self.transpose = transpose
        self.kp = kp
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.init = False

    def run(self, acc, gy):
        out = np.empty_like(acc)
        for i in range(len(acc)):
            a = acc[i]
            dt = 1 / 200
            norm = np.linalg.norm(a)
            if norm > 1e-6:
                if not self.init:
                    self.q = O._quat_between(np.array([0.0, 0.0, 1.0]), a / norm)
                    self.init = True
                r = O._quat_to_matrix(self.q)
                g_hat = (r.T if self.transpose else r) @ np.array([0.0, 0.0, 1.0])
                if self.kp:
                    err = np.cross(a / norm, g_hat)
                    trust = np.clip(1.0 - abs(norm / ACC_G - 1.0), 0.0, 1.0)
                    omega = gy[i] + self.kp * trust * err
                else:
                    omega = gy[i]
                dq = 0.5 * O._quat_mult(self.q, np.array([0.0, *omega]))
                self.q = self.q + dq * dt
                self.q /= np.linalg.norm(self.q)
                r = O._quat_to_matrix(self.q)
                g = (r.T if self.transpose else r) @ np.array([0.0, 0.0, ACC_G])
            else:
                dq = 0.5 * O._quat_mult(self.q, np.array([0.0, *gy[i]]))
                self.q = self.q + dq * dt
                self.q /= np.linalg.norm(self.q)
                r = O._quat_to_matrix(self.q)
                g = (r.T if self.transpose else r) @ np.array([0.0, 0.0, ACC_G])
            out[i] = a - g
        return out


def main():
    f = sorted(glob.glob("data/windows_v1/*m1.csv"))[0]
    acc, gy = load(f)
    gacc = acc + np.array([0, 0, ACC_G])
    print(f"{'变体':28s} {'残差范数':>10s} {'与真值相关':>10s}")
    for transpose in (False, True):
        for kp in (0.0, 0.2, 0.6):
            out = Variant(transpose, kp).run(gacc, gy)
            res = np.linalg.norm(out, axis=1).mean()
            corr = np.corrcoef(out.ravel(), acc.ravel())[0, 1]
            name = f"R{'.T' if transpose else '  '} kp={kp}"
            print(f"{name:28s} {res:10.3f} {corr:10.3f}")


if __name__ == "__main__":
    main()
