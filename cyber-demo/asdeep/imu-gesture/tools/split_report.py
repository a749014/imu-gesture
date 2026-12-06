"""复现训练时的划分，打印数据集划分表（每个类别在 train/val/test 里各多少）。

用法（参数要和训练时一致）：
    python -X utf8 -m tools.split_report --data data/windows_v2 --window-size 400 \
        --split random --test-ratio 0.2 --val-ratio 0.2 --seed 42 [--save data/split_f3.npz]

--split subject 时按被试划分（同一被试的窗口整组进同一集合）；--split random 时按类别分层随机。
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np

from imu_gesture.config import load_config
from imu_gesture.data import discover_trials, make_windows, split_by_subject, split_random


def md5_rows(X: np.ndarray) -> list[str]:
    out = []
    for w in X:
        out.append(hashlib.md5(np.ascontiguousarray(w, dtype=np.float32).tobytes()).hexdigest())
    return out


def table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(header)) + " |"
    sep = "|" + "|".join("-" * (widths[i] + 2) for i in range(len(header))) + "|"
    body = ["| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(r)) + " |" for r in rows]
    return "\n".join([line, sep] + body)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/windows_v2")
    ap.add_argument("--config", default="config/gestures.json")
    ap.add_argument("--window-size", type=int, default=400)
    ap.add_argument("--split", choices=["subject", "random"], default="random")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", default="")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.window_size = args.window_size
    trials = discover_trials(args.data, cfg, gravity=False)
    X, y, _groups, subjects = make_windows(trials, cfg)
    print(f"[data] {len(trials)} 个 trial -> {len(X)} 个窗口，{len(set(subjects))} 名被试")

    if args.split == "random":
        tr, va, te = split_random(y, test_ratio=args.test_ratio, val_ratio=args.val_ratio, seed=args.seed)
        print(f"[split] 类别分层随机  seed={args.seed}  比例 ≈ "
              f"{1 - args.test_ratio - args.val_ratio:.0%}/{args.val_ratio:.0%}/{args.test_ratio:.0%}")
    else:
        tr, va, te = split_by_subject(subjects, seed=args.seed)
        print(f"[split] 按被试  test={sorted(set(subjects[te]))}  val={sorted(set(subjects[va]))}")
    print(f"[split] train={len(tr)}  val={len(va)}  test={len(te)}")

    rows = []
    for gid, g in enumerate(cfg.gestures):
        n_tr = int((y[tr] == gid).sum())
        n_va = int((y[va] == gid).sum())
        n_te = int((y[te] == gid).sum())
        rows.append([f"{gid + 1}. {g.label}", str(n_tr), str(n_va), str(n_te),
                     str(n_tr + n_va + n_te)])
    rows.append(["合计", str(len(tr)), str(len(va)), str(len(te)), str(len(X))])
    print()
    print(table(rows, ["类别（MovementId）", "train", "val", "test", "总计"]))

    # 重复窗口检查：完全相同的窗口出现在不同集合里，指标会虚高
    hashes = md5_rows(X)
    seen: dict[str, int] = {}
    dup = 0
    cross = 0
    split_of = {int(i): "train" for i in tr}
    split_of.update({int(i): "val" for i in va})
    split_of.update({int(i): "test" for i in te})
    for i, h in enumerate(hashes):
        if h in seen:
            dup += 1
            if split_of[i] != split_of[seen[h]]:
                cross += 1
        seen.setdefault(h, i)
    print(f"\n[dup] 完全重复的窗口 {dup} 个；其中跨集合重复 {cross} 个"
          f"（跨集合重复越多，指标越乐观）")

    if args.save:
        np.savez(args.save, train=tr, val=va, test=te, y=y, subjects=subjects)
        print(f"[save] 划分索引 -> {args.save}")


if __name__ == "__main__":
    main()
