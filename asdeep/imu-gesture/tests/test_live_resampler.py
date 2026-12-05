"""实时流重采样器单测（/api/live 在设备采样率 ≠ 200Hz 时用到的类）。

运行：python test_live_resampler.py
"""
from __future__ import annotations

import unittest

import numpy as np

from imu_gesture.serve import _StreamingResampler


class TestStreamingResampler(unittest.TestCase):
    def test_constant_signal_stays_constant(self):
        r = _StreamingResampler(200.0)
        out = []
        t = 0.0
        row = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        for _ in range(10):
            ts = t + np.arange(5) * 0.01          # 100Hz 设备，5 个样本 = 50ms
            out.append(r.feed(ts, np.tile(row, (5, 1))))
            t += 0.05
        y = np.concatenate(out)
        self.assertGreaterEqual(len(y), 90)       # 0.5 秒 -> 约 100 个 200Hz 样本
        self.assertTrue(np.allclose(y, row, atol=1e-5))

    def test_linear_ramp_stays_linear(self):
        r = _StreamingResampler(200.0)
        out = []
        t0 = 0.0
        for _ in range(20):
            ts = t0 + np.arange(4) * 0.01          # 100Hz
            vals = 2.0 * ts                        # x(t) = 2t
            xs = np.repeat(vals[:, None], 6, axis=1)
            out.append(r.feed(ts, xs))
            t0 += 0.04
        y = np.concatenate(out)[:, 0]
        d = np.diff(y)
        self.assertGreater(len(y), 50)
        self.assertTrue(np.all(d > 0))
        self.assertTrue(np.allclose(d, d.mean(), rtol=0.05))  # 斜率恒定，无跳变

    def test_empty_feed_is_noop(self):
        r = _StreamingResampler(200.0)
        y = r.feed(np.array([]), np.zeros((0, 6)))
        self.assertEqual(y.shape, (0, 6))


if __name__ == "__main__":
    unittest.main()
