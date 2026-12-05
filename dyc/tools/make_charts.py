"""为 dyc 四个权重补实验图：训练曲线（来自旧日志）、混淆矩阵、风格/类别分布差异。

所有图输出到 dyc/report/charts/。运行环境：conda activate guanganzhiyi
用法：
    python -m tools.make_charts            # 只画不需要数据的图
    python -m tools.make_charts --with-test1   # 额外用 test_1.csv 做外部检验
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "charts"
OLD = ROOT.parent / "dyc(old)"          # 旧训练日志所在目录（只读引用）

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "Droid Sans Fallback", "WenQuanYi Micro Hei", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# 四个 run 对应的旧训练日志与简述（日志里 "saved -> runs\\<name>" 一一对应）
RUN_LOGS = {
    "a9-20261130-011209": ("train_si_all9.log", "全部被试 · 逐窗标准化 · 9 类"),
    "a9-20261130-010829": ("train_si_all.log", "全部被试 · 逐窗标准化 · 含无动作"),
    "a9-20261130-010420": ("train_si.log", "S07 留出 · 逐窗标准化 · 9 类"),
    "a9-20261130-011510": ("train_si_s07_9.log", "S07 留出 · 逐窗标准化 · 9 类(早停)"),
}

EPOCH_RE = re.compile(
    r"epoch\s+(\d+)\s+loss=([\d.]+)\s+(?:train_acc=([\d.]+)\s+)?(?:acc=([\d.]+)\s+)?val_f1=([\d.]+)"
)


def parse_log(path: Path) -> dict:
    """从旧训练日志里抽取逐轮 loss / acc / val_f1 与最终 [test S07] 结果。"""
    loss, acc, f1 = [], [], []
    test = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = EPOCH_RE.search(line)
        if m:
            loss.append(float(m.group(2)))
            acc.append(float(m.group(3) or m.group(4)))
            f1.append(float(m.group(5)))
        t = re.search(r"\[test S07\] acc=([\d.]+) macro-F1=([\d.]+) n=(\d+)", line)
        if t:
            test = {"acc": float(t.group(1)), "f1": float(t.group(2)), "n": int(t.group(3))}
    return {"epochs": np.arange(1, len(loss) + 1), "loss": loss, "acc": acc, "val_f1": f1, "test": test}


def plot_curves() -> None:
    """四个 a9 模型的训练曲线（loss / train_acc / val_macro_f1）拼成 1×4 子图。"""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2), sharey=False)
    for ax, (run, (log, desc)) in zip(axes, RUN_LOGS.items()):
        h = parse_log(OLD / log)
        if not h["loss"]:
            ax.set_visible(False)
            continue
        ax.plot(h["epochs"], h["loss"], color="#1f77b4", label="train loss")
        ax.plot(h["epochs"], h["acc"], color="#2ca02c", label="train acc")
        ax.plot(h["epochs"], h["val_f1"], color="#d62728", label="val macro-F1")
        best = int(np.argmax(h["val_f1"]))
        ax.scatter(h["epochs"][best], h["val_f1"][best], s=40, color="#d62728", zorder=5)
        t = h["test"] or {}
        ax.set_title(f"{run}\n{desc}\ntest S07 acc={t.get('acc', float('nan')):.3f} "
                     f"macro-F1={t.get('f1', float('nan')):.3f} (n={t.get('n', 0)})", fontsize=9)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("value")
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle("dyc a9 系列：训练曲线（数据来自旧训练日志 train_*.log）", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=140)
    plt.close(fig)
    print("saved", OUT / "training_curves.png")


def plot_lopo() -> None:
    """六折留一被试 LOPO 的 macro-F1 柱状图（数值来自旧 retrain_report.html）。"""
    subs = ["S01", "S02", "S03", "S04", "S05", "S07"]
    acc = [0.896, 0.945, 0.763, 0.701, 0.927, 0.727]
    f1 = [0.814, 0.914, 0.791, 0.715, 0.878, 0.730]
    x = np.arange(len(subs))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, acc, 0.4, label="accuracy", color="#4c72b0")
    ax.bar(x + 0.2, f1, 0.4, label="macro-F1", color="#dd8452")
    ax.axhline(np.mean(f1), ls="--", color="red", lw=1, label=f"平均 macro-F1 = {np.mean(f1):.3f}")
    ax.set_xticks(x, subs)
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("score")
    ax.set_title("dyc 9 类逐窗标准化模型：留一被试（LOPO，6 折）", fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "lopo_6fold.png", dpi=140)
    plt.close(fig)
    print("saved", OUT / "lopo_6fold.png")


def plot_iteration() -> None:
    """迭代历程：六次重训 + 四个 a9 变体在 test_1 的 18 段手势命中数。"""
    stages = [
        ("原部署\n(FXA 特征)", 3, "#999999"),
        ("重训A\n常规归一化", 7, "#bbbbbb"),
        ("重训B\n逐窗标准化", 8, "#9ecae1"),
        ("重训C\n全部被试+空转", 8, "#6baed6"),
        ("重训E\nS07留出9类", 10, "#4292c6"),
        ("重训D\n全部被试9类", 11, "#2171b5"),
        ("a9-180852\n9类", 11, "#e6550d"),
        ("a9-181016\n10类", 9, "#fd8d3c"),
        ("a9-181233\n角度固定尺度", 6, "#e6550d"),
        ("a9-181743\n类别加权+focal", 11, "#fd8d3c"),
        ("四模型\n概率融合", 15, "#a63603"),
    ]
    fig, ax = plt.subplots(figsize=(12, 4))
    xs = np.arange(len(stages))
    heights = [s[1] for s in stages]
    ax.bar(xs, heights, color=[s[2] for s in stages], alpha=0.85)
    ax.axhline(18, ls="--", color="gray", lw=1, label="18 个手势段上限")
    for i, s in enumerate(stages):
        ax.text(i, s[1] + 0.3, str(s[1]), ha="center", fontsize=8.5)
    ax.set_xticks(xs, [s[0] for s in stages], fontsize=7.5)
    ax.set_ylabel("test_1 命中手势段（共 18 段）")
    ax.set_ylim(0, 20)
    ax.set_title("dyc：3/18 → 11/18（单模型）→ 15/18（四模型融合）的迭代轨迹", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "iteration_hits.png", dpi=140)
    plt.close(fig)
    print("saved", OUT / "iteration_hits.png")


def plot_norm_compare() -> None:
    """四个 a9 权重的归一化 mean/std 对比，说明 181233 的角度固定尺度差异。"""
    meta = json.loads((ROOT / "out" / "checkpoint_meta.json").read_text(encoding="utf-8"))
    names = ["accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ", "angX", "angY", "angZ"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4), sharex=True)
    xs = np.arange(9)
    for m in meta:
        axes[0].plot(xs, m["std"], "o-", label=m["run"][3:], ms=4)
        axes[1].plot(xs, m["mean"], "s--", label=m["run"][3:], ms=4)
    for ax, title in zip(axes, ["每通道 std（训练集统计）", "每通道 mean"]):
        ax.set_xticks(xs, names, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle("四个 a9 权重的归一化参数：181233 的 angX/Y/Z std≈0.48/0.15/0.33 = 固定 30° 尺度",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(OUT / "norm_compare.png", dpi=140)
    plt.close(fig)
    print("saved", OUT / "norm_compare.png")


def plot_confusion(run: str, save_name: str) -> None:
    """用 test_1.csv 对单个模型做外部检验，画混淆矩阵（行=真实，列=预测）。

    9 类模型没有「无动作」输出，真实无动作段不参与统计。
    """
    import sys

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tools"))
    import pandas as pd

    import train_angle9 as t9
    from imu_gesture.config import Config
    from imu_gesture.model import build_model

    # 原脚本把 TEST1 写死成 Windows 桌面路径，这里改指本仓库上一层的 test_1.csv
    t9.TEST1 = ROOT.parent / "test_1.csv"

    ck = torch.load(ROOT / "runs" / run / "model.pt", map_location="cpu", weights_only=False)
    cfg = Config.from_dict(ck["config"])
    model = build_model(len(cfg.gestures), in_ch=ck.get("in_ch", 6))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    nc = len(cfg.gestures)
    labels = [g.label for g in cfg.gestures]
    nn = 6 if ck.get("extra", {}).get("norm") == "angle-fixed" else None

    cm = np.zeros((nc, nc), int)
    for mid, Xw, _n in t9.load_test1(True):
        if mid > nc:
            continue
        p = t9.probs_of(model, t9.zscore(Xw, nn), ck["mean"], ck["std"]).mean(0)
        cm[mid - 1, int(p.argmax())] += 1

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(nc), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(nc), labels, fontsize=8)
    for i in range(nc):
        for j in range(nc):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("预测")
    ax.set_ylabel("真实")
    ax.set_title(f"{run} · test_1 外部检验（整段概率平均）\n"
                 f"命中 {int(np.trace(cm))}/{int(cm.sum())} 段", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / save_name, dpi=140)
    plt.close(fig)
    print(f"saved {OUT / save_name}  hit={int(np.trace(cm))}/{int(cm.sum())}")
    # 供报告引用：混淆矩阵原始计数落盘（文件名与 png 一致）
    json.dump({"run": run, "cm": cm.tolist(), "labels": labels,
               "hit": int(np.trace(cm)), "total": int(cm.sum())},
              open(OUT / save_name.replace(".png", ".json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


def main() -> None:
    """入口：生成全部图表。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-test1", action="store_true", help="额外用 test_1.csv 画混淆矩阵")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    plot_curves()
    plot_lopo()
    plot_iteration()
    plot_norm_compare()
    if args.with_test1:
        plot_confusion("a9-20261130-180852", "cm_a9-180852.png")
        plot_confusion("a9-20261130-181016", "cm_a9-181016.png")
        plot_confusion("a9-20261130-181233", "cm_a9-181233.png")
        plot_confusion("a9-20261130-181743", "cm_a9-181743.png")


if __name__ == "__main__":
    main()
