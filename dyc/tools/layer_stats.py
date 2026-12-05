"""统计 IMUNet 各层参数量与单窗口推理耗时，供实验日志引用。

用法：python -m tools.layer_stats
"""
from __future__ import annotations

import time

import numpy as np
import torch

from imu_gesture.model import build_model


def main() -> None:
    """打印各模块参数量、总参数量与 CPU 单窗口推理时延（预热 50 次、计时 300 次）。"""
    for in_ch, nc in [(9, 9), (9, 10)]:
        m = build_model(nc, in_ch=in_ch).eval()
        print(f"\n=== IMUNet in_ch={in_ch}, num_classes={nc} ===")
        total = 0
        for name, mod in m.named_children():
            n = sum(p.numel() for p in mod.parameters())
            total += n
            print(f"  {name:10s} {n:>8,d}")
        print(f"  {'total':10s} {total:>8,d}")

        x = torch.randn(1, in_ch, 400)
        with torch.no_grad():
            for _ in range(50):
                m(x)
            t0 = time.perf_counter()
            for _ in range(300):
                m(x)
            dt = (time.perf_counter() - t0) / 300 * 1000
        print(f"  CPU 单窗口推理 {dt:.2f} ms")

    # 概率平均融合：4 个头各一次前向
    heads = [build_model(n, in_ch=9).eval() for n in (9, 10, 10, 10)]
    x = torch.randn(1, 9, 400)
    with torch.no_grad():
        for _ in range(30):
            for h in heads:
                h(x)
        t0 = time.perf_counter()
        for _ in range(200):
            for h in heads:
                h(x)
        dt = (time.perf_counter() - t0) / 200 * 1000
    print(f"\n四头融合单窗口 {dt:.2f} ms")


if __name__ == "__main__":
    main()
