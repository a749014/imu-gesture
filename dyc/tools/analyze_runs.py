"""解包 runs/ 下四个权重，打印结构、归一化参数、参数量与配置差异。

用法：python -m tools.analyze_runs
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """遍历 runs/*/model.pt，输出每个检查点的元信息（供实验日志引用）。"""
    rows = []
    for d in sorted((ROOT / "runs").iterdir()):
        ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
        cfg = ck["config"]
        sd = ck["state_dict"]
        n_params = int(sum(v.numel() for v in sd.values()))
        info = {
            "run": d.name,
            "in_ch": int(ck.get("in_ch", 6)),
            "n_classes": len(cfg["gestures"]),
            "labels": [g["label"] for g in cfg["gestures"]],
            "window_size": cfg["window_size"],
            "stride": cfg["stride"],
            "sample_rate": cfg["sample_rate"],
            "accel_unit": cfg["accel_unit"],
            "gyro_unit": cfg["gyro_unit"],
            "gravity_compensation": cfg["gravity_compensation"],
            "extra": ck.get("extra", {}),
            "mean": np.round(np.asarray(ck["mean"]), 4).tolist(),
            "std": np.round(np.asarray(ck["std"]), 4).tolist(),
            "n_params": n_params,
            "ckpt_keys": list(ck.keys()),
            "tensor_shapes": {k: list(v.shape) for k, v in sd.items()},
        }
        rows.append(info)
        print("=" * 72)
        print(d.name, "| in_ch =", info["in_ch"], "| classes =", info["n_classes"])
        print("  labels:", info["labels"])
        print("  window/stride/sr:", info["window_size"], info["stride"], info["sample_rate"])
        print("  units:", info["accel_unit"], info["gyro_unit"], "grav_comp:", info["gravity_compensation"])
        print("  extra:", info["extra"])
        print("  mean:", info["mean"])
        print("  std :", info["std"])
        print("  params:", f"{n_params:,}")
        print("  ckpt keys:", info["ckpt_keys"])

    out = ROOT / "out" / "checkpoint_meta.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
