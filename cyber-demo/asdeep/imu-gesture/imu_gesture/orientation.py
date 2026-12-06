"""姿态解算与去重力（互补滤波）。

加速度计长期稳定但噪声大、对线性加速度敏感；陀螺仪短期精确但积分会漂移。
互补滤波把两者按"高频信陀螺、低频信加速度"融合，得到重力方向，再从
加速度读数里减掉重力，剩下的才是手部真实运动产生的线性加速度。
"""
from __future__ import annotations

import numpy as np

GRAVITY = 9.80665


def _quat_mult(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _quat_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """把方向 a 旋转到 b 的四元数。"""
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if d > 1.0 - 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    if d < -1.0 + 1e-6:
        axis = np.cross(a, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, np.array([0.0, 1.0, 0.0]))
        axis /= np.linalg.norm(axis)
        return np.array([0.0, *axis])
    axis = np.cross(a, b)
    q = np.array([1.0 + d, *axis])
    return q / np.linalg.norm(q)


class GravityRemover:
    """流式去重力：逐样本更新姿态，可直接用于实时推理。

    参数
    ----
    fs : 采样率 (Hz)
    kp : 加速度计校正增益，越大越信任加速度计（默认 0.6）
    """

    def __init__(self, fs: float, kp: float = 0.6, accel_unit: str = "m_s2"):
        self.fs = float(fs)
        self.kp = float(kp)
        # scale = 1g 在当前单位下的模长（g 单位下为 1，m/s² 下为 9.81）
        self.scale = 1.0 if accel_unit == "g" else GRAVITY
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self._initialized = False

    def reset(self) -> None:
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self._initialized = False

    def gravity_vector(self) -> np.ndarray:
        """当前姿态下重力在传感器坐标系中的方向。"""
        r = _quat_to_matrix(self.q)
        return r @ np.array([0.0, 0.0, self.scale], dtype=float)

    def update(self, acc: np.ndarray, gyro_rad: np.ndarray, dt: float | None = None) -> np.ndarray:
        """输入单帧 acc (3,) 与 gyro (3,) rad/s，返回去重力后的线性加速度。"""
        dt = (1.0 / self.fs) if dt is None else dt
        acc = np.asarray(acc, dtype=float)
        gyro = np.asarray(gyro_rad, dtype=float)

        norm = np.linalg.norm(acc)
        if norm > 1e-6:
            if not self._initialized:
                # 首帧直接用重力方向对齐，跳过滤波器 1–2 s 的收敛过程
                self.q = _quat_between(np.array([0.0, 0.0, 1.0]), acc / norm)
                self._initialized = True
            a_hat = acc / norm
            r = _quat_to_matrix(self.q)
            g_hat = r @ np.array([0.0, 0.0, 1.0])
            err = np.cross(a_hat, g_hat)

            # 加速度模长接近 1g 时才认为"可信"，剧烈运动时降低校正权重
            trust = np.clip(1.0 - abs(norm / self.scale - 1.0), 0.0, 1.0)
            omega = gyro + self.kp * trust * err
            dq = 0.5 * _quat_mult(self.q, np.array([0.0, *omega]))
            self.q = self.q + dq * dt
            self.q /= np.linalg.norm(self.q)
        else:
            dq = 0.5 * _quat_mult(self.q, np.array([0.0, *gyro]))
            self.q = self.q + dq * dt
            self.q /= np.linalg.norm(self.q)

        return acc - self.gravity_vector()


def remove_gravity(
    acc: np.ndarray,
    gyro_rad: np.ndarray,
    fs: float,
    kp: float = 0.6,
) -> np.ndarray:
    """离线整段去重力。输入 (N,3) 加速度与 (N,3) 角速度(rad/s)。"""
    remover = GravityRemover(fs, kp=kp)
    out = np.empty_like(acc, dtype=np.float64)
    for i in range(len(acc)):
        out[i] = remover.update(acc[i], gyro_rad[i])
    return out.astype(np.float32)
