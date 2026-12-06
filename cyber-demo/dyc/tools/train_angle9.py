r"""在 features3（新数据）上加入 angle_rel 三通道（9 通道）训练，并用 test_1 外部检验。

通道顺序：[lin_acc 3, gyro 3, angle_rel 3]；angle_rel 为相对窗口首帧的旋转轨迹（度，unwrap）。
test_1 侧用 AngleX/Y/Z 差分并 unwrap 得到同一语义。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from imu_gesture.config import load_config
from imu_gesture.model import build_model, save_checkpoint

FEAT = ROOT / "data" / "features3" / "features"
G = 9.80665
TEST1 = Path(r"C:\Users\dyc\Desktop\test_1.csv")


def _seq(df, prefix, ax_per=3):
    cols = [c for c in df.columns if c.startswith(prefix)]
    v = df[cols].to_numpy(np.float32).reshape(-1, ax_per, 400).transpose(0, 2, 1)
    return v


def load_features3(drop_idle=True, real_time=False, use_angle=True, use_mag=False):
    acc = _seq(pd.read_csv(FEAT / "seq_lin_acc.csv"), "lin_acc_")
    gyr = _seq(pd.read_csv(FEAT / "seq_gyro.csv"), "gyro_")
    parts = [acc, gyr]
    if use_angle:
        parts.append(_seq(pd.read_csv(FEAT / "seq_angle_rel.csv"), "angle_rel_"))
    if use_mag:
        parts.append(np.linalg.norm(acc, axis=2)[:, :, None])
        parts.append(np.linalg.norm(gyr, axis=2)[:, :, None])
    X = np.concatenate(parts, axis=2).astype(np.float32)
    mid = pd.read_csv(FEAT / "seq_lin_acc.csv")["MovementId"].to_numpy(int)
    y = mid - 1
    keep = np.ones(len(y), bool)
    if drop_idle:
        keep &= y <= 8
    if real_time:
        wm = pd.read_csv(FEAT / "global_scalars.csv")["win_mode"].to_numpy(int)
        keep &= wm != 0
    print(f"[data] {int(keep.sum())} windows, ch={X.shape[2]}, counts={np.bincount(y[keep]).tolist()}", flush=True)
    return X[keep], y[keep]


ANG_SCALE = 30.0


def zscore(X, n_norm=None):
    if n_norm is None or n_norm >= X.shape[2]:
        m = X.mean(axis=1, keepdims=True)
        s = X.std(axis=1, keepdims=True)
        s[s < 1e-3] = 1.0
        return ((X - m) / s).astype(np.float32)
    out = X.copy()
    a = X[:, :, :n_norm]
    m = a.mean(axis=1, keepdims=True)
    s = a.std(axis=1, keepdims=True)
    s[s < 1e-3] = 1.0
    out[:, :, :n_norm] = (a - m) / s
    out[:, :, n_norm:] = X[:, :, n_norm:] / ANG_SCALE
    return out.astype(np.float32)


def augment(x, rng, noise=0.02, amp=(0.5, 2.0), stretch=0.12):
    T = x.shape[0]
    k = int(round(T * (1 + rng.uniform(-stretch, stretch))))
    idx = np.clip(np.linspace(0, T - 1, k).round().astype(int), 0, T - 1)
    x = x[idx]
    if k >= T:
        s = rng.integers(0, k - T + 1)
        x = x[s:s + T]
    else:
        r = np.zeros((T, x.shape[1]), np.float32)
        r[:k] = x
        r[k:] = x[-1]
        x = r
    return (x * rng.uniform(*amp) + rng.normal(0, noise, x.shape).astype(np.float32)).astype(np.float32)


class DS(Dataset):
    def __init__(self, X, y, mean, std, train=False, seed=0):
        self.X, self.y, self.mean, self.std = X, y, mean, std
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.train:
            x = augment(x, self.rng)
        return torch.from_numpy(np.transpose((x - self.mean) / self.std, (1, 0))), int(self.y[i])


@torch.no_grad()
def probs_of(model, X, mean, std, bs=256):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.transpose((X[i:i + bs] - self_mean(mean)) / std, (0, 2, 1))).float()
        out.append(torch.softmax(model(xb), 1).numpy())
    return np.vstack(out)


def self_mean(mean):
    return mean


def macro_f1(y, p, k):
    fs = []
    for c in range(k):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        fs.append(2 * pr * rc / max(pr + rc, 1e-9))
    return float(np.mean(fs))


def windows_from(arr_acc, arr_gyr, arr_ang, W=400, stride=40):
    """返回 [(X(N,W,C), start_idx)]"""
    n = len(arr_acc)
    if n < W:
        pad = W - n
        arr_acc = np.vstack([arr_acc, np.zeros((pad, 3))])
        arr_gyr = np.vstack([arr_gyr, np.zeros((pad, 3))])
        arr_ang = np.vstack([arr_ang, np.repeat(arr_ang[-1:], pad, axis=0)])
        n = W
    starts = list(range(0, n - W + 1, stride))
    if starts[-1] != n - W:
        starts.append(n - W)
    X = np.stack([np.hstack([arr_acc[s:s + W], arr_gyr[s:s + W],
                             arr_ang[s:s + W] - arr_ang[s]]) for s in starts]).astype(np.float32)
    return X, starts


def load_test1(use_angle=True, use_mag=False):
    df = pd.read_csv(TEST1)
    df = df[pd.to_numeric(df["MovementId"], errors="coerce").notna()].reset_index(drop=True)
    chunks, i, n = [], 0, len(df)
    while i < n:
        mid = int(df["MovementId"].iloc[i])
        j = i
        while j < n and int(df["MovementId"].iloc[j]) == mid:
            j += 1
        k = max(1, int(round((j - i) / 400)))
        edges = np.linspace(i, j, k + 1).round().astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            chunks.append((mid, a, b))
        i = j
    out = []
    for mid, a, b in chunks:
        sub = df.iloc[a:b]
        acc = sub[["AccX(g)", "AccY(g)", "AccZ(g)"]].to_numpy(np.float64) * G
        gyr = np.deg2rad(sub[["GyroX(deg/s)", "GyroY(deg/s)", "GyroZ(deg/s)"]].to_numpy(np.float64))
        ang = np.unwrap(np.radians(sub[["AngleX(deg)", "AngleY(deg)", "AngleZ(deg)"]].to_numpy(np.float64)),
                        axis=0, period=2 * np.pi)
        ang = np.degrees(ang)
        # 去重力：用每一帧的实测模长估计重力（本文件含重力）
        if np.median(np.linalg.norm(acc, axis=1)) > 5.5:
            from imu_gesture.orientation import remove_gravity
            acc = remove_gravity(acc, gyr, 200.0)
        X, _ = windows_from(acc, gyr, ang if use_angle else np.zeros_like(acc))
        if use_mag:
            X = np.concatenate([X, np.linalg.norm(X[:, :, :3], axis=2)[:, :, None],
                                np.linalg.norm(X[:, :, 3:6], axis=2)[:, :, None]], axis=2).astype(np.float32)
        out.append((mid, X, len(acc)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--real-time", action="store_true")
    ap.add_argument("--drop-idle", action="store_true", default=True)
    ap.add_argument("--no-angle", action="store_true")
    ap.add_argument("--with-idle", action="store_true", help="保留 MovementId=10（10 类）")
    ap.add_argument("--mag", action="store_true", help="追加 |a|、|w| 两路幅值通道")
    ap.add_argument("--keep-angle-scale", action="store_true", help="角度通道不做 z-score，按固定 30° 缩放")
    ap.add_argument("--cw", action="store_true", help="类别加权（逆频率平方根）")
    ap.add_argument("--focal", type=float, default=0.0, help="focal loss 的 gamma，0 表示关闭")
    args = ap.parse_args()

    use_angle = not args.no_angle
    cfg = load_config(ROOT / "config" / "gestures.json")
    if not args.with_idle:
        cfg.gestures = [g for g in cfg.gestures if not g.is_idle]
    cfg.window_size, cfg.stride = 400, 40

    X, y = load_features3(not args.with_idle, args.real_time, use_angle, args.mag)
    NN = 6 if (args.keep_angle_scale and use_angle) else None
    X = zscore(X, NN)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_te = int(0.2 * len(y))
    te, rest = idx[:n_te], idx[n_te:]
    n_va = int(0.15 * len(rest))
    va, tr = rest[:n_va], rest[n_va:]
    mean = X[tr].mean(axis=(0, 1)).astype(np.float32)
    std = X[tr].std(axis=(0, 1)).astype(np.float32)
    std[std < 1e-6] = 1.0

    dl = DataLoader(DS(X[tr], y[tr], mean, std, train=True), batch_size=128, shuffle=True)
    C = X.shape[2]
    model = build_model(len(cfg.gestures), in_ch=C)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    cnt = np.bincount(y[tr], minlength=len(cfg.gestures)).astype(np.float32)
    if args.cw:
        w = np.sqrt(cnt.sum() / np.maximum(cnt, 1.0))
        w = w / w.mean()
        cw = torch.tensor(w, dtype=torch.float32)
        print(f"[loss] class-weight={np.round(w, 2).tolist()}", flush=True)
    else:
        cw = None
    lossf = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.05)
    gamma = args.focal

    def criterion(logits, yb):
        if gamma <= 0:
            return lossf(logits, yb)
        logp = torch.log_softmax(logits, 1)
        p = logp.exp()
        pt = p.gather(1, yb[:, None]).squeeze(1)
        l = -((1 - pt) ** gamma) * logp.gather(1, yb[:, None]).squeeze(1)
        if cw is not None:
            l = l * cw[yb]
        return l.mean()

    best = (-1, None, 0)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        sched.step()
        pv = probs_of(model, X[va], mean, std).argmax(1)
        f1 = macro_f1(y[va], pv, len(cfg.gestures))
        if f1 > best[0]:
            best = (f1, {k: v.clone() for k, v in model.state_dict().items()}, ep)
        if ep % 10 == 0:
            print(f"  ep {ep:3d} loss={tot/len(tr):.4f} val_f1={f1:.3f} best={best[0]:.3f}@{best[2]}", flush=True)
    model.load_state_dict(best[1])
    pt = probs_of(model, X[te], mean, std).argmax(1)
    print(f"[heldout] acc={float((pt==y[te]).mean()):.4f} f1={macro_f1(y[te], pt, len(cfg.gestures)):.4f}", flush=True)

    run = ROOT / "runs" / ("a9-" + pd.Timestamp.now().strftime("%Y%m%d-%H%M%S"))
    run.mkdir(parents=True, exist_ok=True)
    save_checkpoint(run / "model.pt", model, cfg.to_dict(), mean, std,
                    extra={"preprocessing": "per-window-zscore", "channels": "acc+gyro+angle_rel" if use_angle else "acc+gyro",
                          "norm": ("angle-fixed" if (args.keep_angle_scale and use_angle) else "full")})
    print("saved", run, flush=True)

    names = [g.label for g in cfg.gestures]
    ok, res = 0, []
    for mid, Xw, n in load_test1(use_angle, args.mag):
        p = probs_of(model, zscore(Xw, NN), mean, std).mean(0)
        pred = int(p.argmax())
        true_name = names[mid - 1] if mid <= 9 else "无动作"
        hit = mid == pred + 1
        ok += int(hit)
        res.append({"mid": mid, "true": true_name, "pred": names[pred], "conf": float(p[pred]), "n": n, "hit": bool(hit)})
        print(f"  {true_name:6s} -> {names[pred]:6s} {p[pred]:.2f} {'OK' if hit else 'X'}", flush=True)
    print(f"[test_1] {ok}/{len(res)}", flush=True)
    json.dump({"run": run.name, "acc": ok / len(res), "res": res},
              open(ROOT / "out" / f"eval_{run.name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()







