from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

from .config import Config, load_config
from .data import (
    augment_window,
    discover_trials,
    fit_scaler,
    kfold_random,
    lopo_folds,
    make_windows,
    split_by_subject,
    split_random,
)
from .model import build_model, save_checkpoint


def _set_cjk_font() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        try:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            break
        except Exception:
            continue


class WindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray,
                 augment: bool = False, seed: int = 0):
        self.X = X
        self.y = y
        self.mean = mean
        self.std = std
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            x = augment_window(x, self.rng)
        x = (x - self.mean) / self.std
        return torch.from_numpy(np.ascontiguousarray(x.T)).float(), int(self.y[i])


def train_one(
    cfg: Config,
    X: np.ndarray,
    y: np.ndarray,
    tr: np.ndarray,
    va: np.ndarray,
    te: np.ndarray,
    args: argparse.Namespace,
) -> tuple[torch.nn.Module, np.ndarray, dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean, std = fit_scaler(X[tr])
    n_classes = cfg.n_classes

    ds_tr = WindowDataset(X[tr], y[tr], mean, std, augment=True, seed=args.seed)
    ds_va = WindowDataset(X[va], y[va], mean, std)
    ds_te = WindowDataset(X[te], y[te], mean, std)
    ld_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, drop_last=False)
    ld_va = DataLoader(ds_va, batch_size=256, shuffle=False)
    ld_te = DataLoader(ds_te, batch_size=256, shuffle=False)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = build_model(n_classes, in_ch=X.shape[-1]).to(device)
    counts = np.bincount(y[tr], minlength=n_classes).astype(float)
    # 类别权重用 sqrt 逆频率并截断，避免小样本类（如单/双击）权重过大主导损失
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    weights = weights / weights.mean()
    weights = np.clip(weights, 0.5, 4.0)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    best_f1, best_state, best_epoch, patience = -1.0, None, -1, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for xb, yb in ld_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += loss.item() * len(xb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(xb)
        sched.step()

        va_pred, va_true, _ = predict(model, ld_va, device)
        va_f1 = f1_score(va_true, va_pred, average="macro", zero_division=0)
        history.append(
            {"epoch": epoch, "train_loss": loss_sum / max(total, 1),
             "train_acc": correct / max(total, 1), "val_macro_f1": va_f1}
        )
        if args.verbose:
            print(f"  epoch {epoch:3d}  loss={loss_sum / max(total, 1):.4f}  "
                  f"acc={correct / max(total, 1):.3f}  val_f1={va_f1:.3f}")

        if va_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, patience = va_f1, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= args.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    pred, true, probs = predict(model, ld_te, device)
    gesture_ids = [i for i, g in enumerate(cfg.gestures) if not g.is_idle]
    metrics = {
        "cv": args.cv,
        "best_epoch": best_epoch,
        "val_macro_f1": float(best_f1),
        "test_macro_f1": float(f1_score(true, pred, average="macro", zero_division=0)),
        "test_macro_f1_gestures": float(
            f1_score(true, pred, labels=gesture_ids, average="macro", zero_division=0)
        ),
        "test_accuracy": float(accuracy_score(true, pred)),
        "test_weighted_f1": float(f1_score(true, pred, average="weighted", zero_division=0)),
        "per_class_f1": {
            cfg.gestures[i].label: float(v)
            for i, v in enumerate(f1_score(true, pred, average=None, labels=np.arange(n_classes), zero_division=0))
        },
        "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
        "history": history,
    }
    return model, probs, metrics, pred, true, mean, std


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device):
    all_p, all_y, all_prob = [], [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        prob = torch.softmax(logits, dim=1).cpu().numpy()
        all_prob.append(prob)
        all_p.append(prob.argmax(1))
        all_y.append(yb.numpy())
    return np.concatenate(all_p), np.concatenate(all_y), np.concatenate(all_prob)


def plot_confusion(cm: np.ndarray, labels: list[str], out: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 7.2), dpi=160)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("预测", fontsize=12)
    ax.set_ylabel("真实", fontsize=12)
    ax.set_title("混淆矩阵（测试集）", fontsize=14)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def measure_latency(model: nn.Module, window: int, device: torch.device, runs: int = 200) -> float:
    import time

    x = torch.randn(1, 6, window, device=device)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        return (time.perf_counter() - t0) / runs * 1000.0


def main() -> None:
    ap = argparse.ArgumentParser(description="训练手势分类模型（默认 10 类：9 手势 + 静止拒绝类）")
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--config", default="config/gestures.json")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--cv", choices=["holdout", "lopo", "kfold"], default="holdout")
    ap.add_argument("--folds", type=int, default=5, help="--cv kfold 时的折数")
    ap.add_argument("--split", choices=["subject", "random"], default="subject",
                    help="holdout 的划分方式：subject=按被试（跨人），random=按类别分层随机（没有被试信息时）")
    ap.add_argument("--test-ratio", type=float, default=0.2, help="--split random 的测试比例")
    ap.add_argument("--val-ratio", type=float, default=0.2, help="--split random 的验证比例")
    ap.add_argument("--max-folds", type=int, default=0, help="LOPO 只跑前 N 折（0 = 全部）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--no-gravity", action="store_true", help="关闭去重力（对比实验）")
    ap.add_argument("--window-size", type=int, default=0,
                    help="覆盖配置里的窗口点数（0 = 用配置；200Hz 下 400 点 = 2 秒）")
    ap.add_argument("--stride", type=int, default=0, help="覆盖滑窗步长（0 = 用配置）")
    ap.add_argument("--test-subject", default="",
                    help="手动指定测试被试（逗号分隔，如 S04 或 S04,FX），默认按随机分被试")
    ap.add_argument("--val-subject", default="",
                    help="手动指定验证被试（逗号分隔）；不填则从训练被试里取一个")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    _set_cjk_font()
    cfg = load_config(args.config)
    if args.window_size > 0:
        cfg.window_size = args.window_size
        print(f"[cfg] 窗口覆盖为 {cfg.window_size} 点（{cfg.window_size / cfg.sample_rate:.2f} 秒）")
    if args.stride > 0:
        cfg.stride = args.stride
    gravity = cfg.gravity_compensation and not args.no_gravity
    print(f"[data] 读取 {args.data} (采样率 {cfg.sample_rate} Hz, 窗口 {cfg.window_size} 点, 去重力={gravity})")

    trials = discover_trials(args.data, cfg, gravity=gravity)
    if trials and cfg.gravity_compensation and not any(t.gravity_applied for t in trials):
        # 数据本身已是线性加速度（导出工具扣过重力），把这一点写进 checkpoint 的配置，
        # 否则推理端 RecognitionEngine 会按配置再去一次重力，训练/推理输入分布不一致。
        cfg.gravity_compensation = False
        print("[data] 加速度已不含重力 -> 本次训练不再去重力（推理端同样跳过）")
    X, y, groups, subjects = make_windows(trials, cfg)
    present = set(np.unique(y).tolist())
    if len(present) < cfg.n_classes:
        missing = [cfg.gestures[i] for i in range(cfg.n_classes) if i not in present]
        if all(g.is_idle for g in missing):
            cfg.gestures = [g for g in cfg.gestures if not g.is_idle]
            print(f"[data] 这批数据没有静止类样本 -> 本次只训练 {cfg.n_classes} 类手势"
                  "（静止由推理端 motion_gate 拒绝）")
    print(f"[data] {len(trials)} 个 trial -> {len(X)} 个窗口，{len(set(subjects))} 名被试，{cfg.n_classes} 类")

    out_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cv == "lopo":
        folds = lopo_folds(subjects)
        if args.max_folds > 0:
            folds = folds[: args.max_folds]
        f1s = []
        for k, (tr, te) in enumerate(folds):
            test_subj = sorted(str(s) for s in set(subjects[te]))
            # 验证集必须来自训练被试，否则等于用测试人调参
            tr_subjects = np.array(sorted(set(subjects[tr])))
            val_subj = tr_subjects[k % len(tr_subjects)]
            val = np.where(subjects == val_subj)[0]
            tr2 = np.setdiff1d(tr, val)
            print(f"[lopo] fold {k + 1}/{len(folds)}  test={test_subj}  inner-val={val_subj}")
            model, probs, m, pred, true, mean, std = train_one(cfg, X, y, tr2, val, te, args)
            f1 = m["test_macro_f1"]
            f1s.append(f1)
            print(f"        macro-F1 = {f1:.4f}")
        print(f"[lopo] 平均 macro-F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
        (out_dir / "lopo.json").write_text(
            json.dumps({"folds": f1s, "mean": float(np.mean(f1s)), "std": float(np.std(f1s))},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    if args.cv == "kfold":
        # 没有被试信息时的稳健评估：按类别分层随机 K 折，报告均值±标准差。
        folds = kfold_random(y, folds=args.folds, seed=args.seed,
                            test_ratio=args.test_ratio, val_ratio=args.val_ratio)
        f1s, accs = [], []
        for k, (tr, va, te) in enumerate(folds):
            print(f"[kfold] fold {k + 1}/{args.folds}  train={len(tr)} val={len(va)} test={len(te)}")
            model, probs, m, pred, true, mean, std = train_one(cfg, X, y, tr, va, te, args)
            f1s.append(m["test_macro_f1"])
            accs.append(m["test_accuracy"])
            np.save(out_dir / f"fold{k + 1}_pred.npy", pred)
            np.save(out_dir / f"fold{k + 1}_true.npy", true)
            print(f"         macro-F1 = {m['test_macro_f1']:.4f}  acc = {m['test_accuracy']:.4f}"
                  f"  best_epoch = {m['best_epoch']}")
        print(f"[kfold] 平均 macro-F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}"
              f"   平均 accuracy = {np.mean(accs):.4f} ± {np.std(accs):.4f}")
        (out_dir / "kfold.json").write_text(
            json.dumps({"f1": f1s, "acc": accs, "folds": args.folds}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return

    if args.split == "random":
        tr, va, te = split_random(y, test_ratio=args.test_ratio, val_ratio=args.val_ratio, seed=args.seed)
        print(f"[split] 随机分层：test_ratio={args.test_ratio}  val_ratio={args.val_ratio}  seed={args.seed}")
    elif args.test_subject:
        # 手动指定测试/验证被试：合并新旧数据时用来保证“和上一版同一个测试人”，指标可比。
        want_test = [s.strip() for s in args.test_subject.split(",") if s.strip()]
        te = np.where(np.isin(subjects, want_test))[0]
        if len(te) == 0:
            raise SystemExit(f"测试被试 {want_test} 不在数据里（现有被试：{sorted(set(map(str, subjects)))})")
        rest = np.setdiff1d(np.arange(len(subjects)), te)
        if args.val_subject:
            want_val = [s.strip() for s in args.val_subject.split(",") if s.strip()]
            va = np.where(np.isin(subjects, want_val))[0]
        else:
            rest_subjs = sorted(set(subjects[rest]))
            va = np.where(subjects == rest_subjs[args.seed % len(rest_subjs)])[0]
        tr = np.setdiff1d(rest, va)
        print(f"[split] 手动指定：test={want_test}"
              f"{'  val=' + args.val_subject if args.val_subject else ''}")
    else:
        tr, va, te = split_by_subject(subjects, seed=args.seed)
    if args.split == "random":
        print(f"[split] train={len(tr)} val={len(va)} test={len(te)}")
    else:
        print(f"[split] train={len(tr)} val={len(va)} test={len(te)}  "
              f"(test 被试: {sorted(str(s) for s in set(subjects[te]))})")

    model, probs, metrics, pred, true, mean, std = train_one(cfg, X, y, tr, va, te, args)
    metrics["latency_ms_per_window"] = measure_latency(model, cfg.window_size, torch.device(args.device))

    cm = confusion_matrix(true, pred, labels=np.arange(cfg.n_classes))
    plot_confusion(cm, cfg.labels(), out_dir / "confusion_matrix.png")
    save_checkpoint(out_dir / "model.pt", model, cfg.to_dict(), mean, std,
                    extra={"metrics": {k: v for k, v in metrics.items() if k != "history"}})
    cfg.save(out_dir / "config_used.json")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "confusion_matrix.npy").write_bytes(cm.tobytes())

    print("\n[result]")
    print(f"  macro-F1（含静止类）  = {metrics['test_macro_f1']:.4f}")
    print(f"  macro-F1（仅 9 手势） = {metrics['test_macro_f1_gestures']:.4f}")
    print(f"  accuracy              = {metrics['test_accuracy']:.4f}")
    print(f"  延迟/窗口            = {metrics['latency_ms_per_window']:.2f} ms")
    print("\n" + classification_report(true, pred, labels=np.arange(cfg.n_classes),
                                       target_names=cfg.labels(), digits=3, zero_division=0))
    print(f"[save] {out_dir}")


if __name__ == "__main__":
    main()
