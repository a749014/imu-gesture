"""用训练好的模型跑一个真实 CSV（可含多段动作），打印识别结果并可选画图。

    python -m imu_gesture.replay --file data/real/xxx.csv --plot out.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .config import load_config
from .data import load_trials_from_file
from .engine import RecognitionEngine


def _find_run(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit)
    root = Path(__file__).resolve().parent.parent
    runs = sorted(root.glob("runs/*/model.pt"))
    return runs[-1].parent if runs else None


def plot_trials(trials, detections, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    n_total = sum(len(t) for t in trials)
    acc = np.concatenate([t.samples[:, :3] for t in trials])
    gyro = np.degrees(np.concatenate([t.samples[:, 3:] for t in trials]))

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), dpi=130, sharex=True)
    for i, c in enumerate("XYZ"):
        axes[0].plot(acc[:, i], lw=1, label=f"acc {c}")
        axes[1].plot(gyro[:, i], lw=1, label=f"gyro {c}")
    axes[0].set_ylabel("线性加速度 (m/s²)")
    axes[1].set_ylabel("角速度 (°/s)")
    axes[1].set_xlabel("样本序号")

    offset, bounds = 0, [0]
    for t in trials:
        offset += len(t)
        bounds.append(offset)
    for b in bounds[1:-1]:
        for ax in axes:
            ax.axvline(b, color="gray", ls="--", lw=0.8, alpha=0.7)
    for idx, label, prob in detections:
        for ax in axes:
            ax.axvline(idx, color="#0f766e", lw=1.4, alpha=0.9)
        axes[0].annotate(f"{label} {prob:.0%}", (idx, axes[0].get_ylim()[1]),
                         fontsize=10, color="#0f766e", rotation=90, va="top")
    axes[0].legend(loc="upper right", ncol=3, fontsize=8)
    axes[1].legend(loc="upper right", ncol=3, fontsize=8)
    axes[0].set_title(f"IMU 波形与识别结果（{n_total} 个样本，{len(trials)} 段）")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="对真实 CSV 跑识别")
    ap.add_argument("--file", required=True)
    ap.add_argument("--run", default=None, help="训练输出目录，默认取 runs 下最新")
    ap.add_argument("--config", default="config/gestures.json")
    ap.add_argument("--plot", default=None, help="把波形和识别结果画成 PNG")
    ap.add_argument("--no-gravity", action="store_true")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config) if Path(args.config).is_absolute() else root / args.config
    cfg = load_config(cfg_path)

    run = _find_run(args.run)
    if run is None:
        raise SystemExit("没有找到训练好的模型，先运行 train.py")
    engine = RecognitionEngine(run, cfg_path, gravity=not args.no_gravity)

    # 去重力由 engine 内部负责；这里必须传原始数据，否则会重复去重力
    trials = load_trials_from_file(Path(args.file), cfg, gravity=False)
    print(f"[file] {Path(args.file).name} -> {len(trials)} 段，窗口 {engine.window} 点 ({engine.window / engine.fs:.2f}s)")

    detections: list[tuple[int, str, float]] = []
    offset = 0
    for k, t in enumerate(trials):
        acc = t.samples[:, :3]
        an = np.linalg.norm(acc, axis=1)
        gyro_peak = float(np.abs(t.samples[:, 3:]).max())  # 已是 deg/s
        acc_dev = float(np.abs(an - np.median(an)).max())
        kind = "静止" if gyro_peak < 15 and acc_dev < 1.5 else "有动作"
        print(f"\n[片段 {k}] {len(t)} 点 / {len(t) / t.fs:.2f}s  fs≈{t.fs:.0f}Hz  "
              f"标签={t.label or '(无)'}  类型={kind}  角速度峰值={gyro_peak:.0f}°/s")

        if len(t) < engine.window:
            print("  -> 样本不足一个窗口，无法分类（录制时间太短）")
            offset += len(t)
            continue

        engine.reset()
        fired = []
        for i in range(0, len(t), 20):
            fired.extend(engine.push(t.samples[i : i + 20]))
        for d in fired:
            detections.append((offset + int(d.t * t.fs), d.label, d.prob))
            print(f"  -> 触发 {d.label}  {d.prob:.0%}  @ {d.t:.2f}s")
        if not fired:
            top = engine.topk(3)
            print(f"  -> 未触发（最高: {top[0][0]} {top[0][1]:.0%}）" if top else "  -> 未触发")
        offset += len(t)

    if args.plot:
        plot_trials(trials, detections, Path(args.plot))
        print(f"\n[plot] {args.plot}")


if __name__ == "__main__":
    main()
