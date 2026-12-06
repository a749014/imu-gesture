"""
infer.py -- standalone inference for the MoE gesture classifier.

This file + a `.pth` is all you need.  Nothing else from the training project is
required: the checkpoint carries the architecture config, the class names, the
channel order, the feature names and the normalisation statistics, and the
network definition is reproduced below.

Install
-------
    pip install numpy torch            # pandas is only needed for --index/--dir

Use
---
    # 1) a window of the feature tables (what the model was trained on)
    python infer.py --ckpt moe_seqonly_best.pth --data <features dir> --index 42
    python infer.py --ckpt moe_seqonly_best.pth --data <features dir> --dir --limit 20

    # 2) your own precomputed window: .npz with seq [11,400] (+ optional glob [382])
    python infer.py --ckpt moe_seqonly_best.pth --npz window.npz

    # 3) a raw 6-axis recording, features computed on the fly
    python infer.py --ckpt moe_seqonly_best.pth --raw-csv recording.csv

    # 4) machine-readable output / latency
    python infer.py --ckpt moe_seqonly_best.pth --index 42 --json
    python infer.py --ckpt moe_seqonly_best.pth --benchmark 200

Python API
----------
    from infer import GestureClassifier
    clf = GestureClassifier("moe_seqonly_best.pth")
    clf.predict_features(seq)                 # seq: [400, 11] or [11, 400]
    clf.predict_features(seq, glob)           # + the 382 window-level features
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Network definition -- must stay byte-for-byte compatible with training so the
# state_dict keys line up.  Do not rename the submodules.
# --------------------------------------------------------------------------- #
class SEBlock1D(nn.Module):
    """Squeeze-and-excitation over the channel axis."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=2)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(2)


class ResidualBlock1D(nn.Module):
    """Two-conv residual block with optional dilation and channel attention."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7,
                 dilation: int = 1, dropout: float = 0.1, use_se: bool = True):
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=pad,
                               dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad,
                               dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch) if use_se else nn.Identity()
        self.drop = nn.Dropout(dropout)

        self.shortcut = nn.Identity()
        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, bias=False), nn.BatchNorm1d(out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        h = self.drop(h)
        return F.relu(h + self.shortcut(x))


class ResNetExpert1D(nn.Module):
    """A 1-D residual stack, pooled to a single feature vector."""

    def __init__(self, in_ch: int, widths: List[int], kernel: int = 7,
                 dilations: List[int] | None = None, out_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        dilations = dilations or [1] * len(widths)
        blocks, c_prev = [], in_ch
        for w, d in zip(widths, dilations):
            blocks.append(ResidualBlock1D(c_prev, w, kernel_size=kernel,
                                          dilation=d, dropout=dropout))
            c_prev = w
        self.blocks = nn.Sequential(*blocks)
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Linear(c_prev, out_dim), nn.LayerNorm(out_dim), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.blocks(x))


# expert zoo -- same four receptive fields as in training
DEFAULT_EXPERT_SPECS: List[Dict] = [
    {"widths": [64, 64],      "kernel": 7, "dilations": [1, 1]},
    {"widths": [96, 96],      "kernel": 5, "dilations": [1, 2]},
    {"widths": [128, 128],    "kernel": 3, "dilations": [1, 2]},
    {"widths": [64, 64, 64],  "kernel": 9, "dilations": [1, 1, 1]},
]


class MoEFeatureNet(nn.Module):
    """Shared stem + K ResNet experts + top-k router (+ optional window-feature branch)."""

    def __init__(self, in_channels: int, seq_len: int, n_classes: int,
                 global_dim: int = 0, use_global: bool = True, n_experts: int = 4,
                 top_k: int = 2, expert_dim: int = 128, stem_channels: int = 64,
                 global_hidden: int = 256, global_out: int = 128,
                 dropout: float = 0.2, expert_specs: List[Dict] | None = None,
                 router_use_global: bool = False):
        super().__init__()
        expert_specs = expert_specs or DEFAULT_EXPERT_SPECS[:n_experts]
        self.n_experts = len(expert_specs)
        self.top_k = min(top_k, self.n_experts)
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.expert_dim = expert_dim
        self.stem_channels = stem_channels
        self.use_global = bool(use_global) and global_dim > 0
        self.global_dim = int(global_dim) if self.use_global else 0
        self.global_out = int(global_out)
        self.router_use_global = bool(router_use_global) and self.use_global

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.ReLU(inplace=True),
        )
        self.experts = nn.ModuleList([
            ResNetExpert1D(stem_channels, spec["widths"], spec.get("kernel", 7),
                           spec.get("dilations"), out_dim=expert_dim,
                           dropout=dropout * 0.5)
            for spec in expert_specs
        ])
        router_in = stem_channels * 2 + (self.global_out if self.router_use_global else 0)
        self.router = nn.Sequential(
            nn.Linear(router_in, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, self.n_experts),
        )
        if self.use_global:
            self.global_encoder = nn.Sequential(
                nn.Linear(self.global_dim, global_hidden),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(global_hidden, self.global_out),
                nn.GELU(),
                nn.LayerNorm(self.global_out),
            )
        else:
            self.global_encoder = None

        head_in = expert_dim + (self.global_out if self.use_global else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, expert_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_dim, n_classes),
        )

    def _as_bct(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == self.in_channels:
            return x
        return x.transpose(1, 2).contiguous()

    def forward(self, seq: torch.Tensor,
                glob: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        x = self._as_bct(seq)
        stem = self.stem(x)

        glob_feat = None
        if self.use_global:
            if glob is None:                     # z-scored inputs have mean 0
                glob = seq.new_zeros(seq.size(0), self.global_dim)
            glob_feat = self.global_encoder(glob.float())

        pooled = torch.cat([stem.mean(dim=2), stem.amax(dim=2)], dim=1)
        if self.router_use_global and glob_feat is not None:
            pooled = torch.cat([pooled, glob_feat], dim=1)
        probs = F.softmax(self.router(pooled), dim=-1)
        gates, idx = torch.topk(probs, self.top_k, dim=-1)
        gates = gates / gates.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        stacked = torch.stack([e(stem) for e in self.experts], dim=1)
        weights = torch.zeros_like(probs)
        weights.scatter_(1, idx, gates)
        fused = torch.einsum("bk,bkd->bd", weights, stacked)

        head_in = fused if glob_feat is None else torch.cat([fused, glob_feat], dim=1)
        return {
            "logits": self.head(head_in),
            "router_probs": probs,
            "expert_idx": idx,
            "gates": gates,
        }


def build_model(cfg: Dict) -> MoEFeatureNet:
    n_experts = int(cfg.get("n_experts", 4))
    return MoEFeatureNet(
        in_channels=int(cfg.get("in_channels", 11)),
        seq_len=int(cfg.get("seq_len", 400)),
        n_classes=int(cfg.get("n_classes", 10)),
        global_dim=int(cfg.get("global_dim", 382)),
        use_global=bool(cfg.get("use_global", True)),
        n_experts=n_experts,
        top_k=int(cfg.get("top_k", 2)),
        expert_dim=int(cfg.get("expert_dim", 128)),
        stem_channels=int(cfg.get("stem_channels", 64)),
        global_hidden=int(cfg.get("global_hidden", 256)),
        global_out=int(cfg.get("global_out", 128)),
        dropout=float(cfg.get("dropout", 0.2)),
        expert_specs=DEFAULT_EXPERT_SPECS[:n_experts],
        router_use_global=bool(cfg.get("router_use_global", False)),
    )


def load_checkpoint(path, map_location="cpu") -> Dict:
    """torch.load with weights_only=True, with a narrow fallback for old metadata."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        import numpy as _np
        import torch.torch_version as _tv
        safe = [_tv.TorchVersion, _np.dtype]
        try:
            from numpy._core.multiarray import scalar as _np_scalar
        except ImportError:
            from numpy.core.multiarray import scalar as _np_scalar
        safe.append(_np_scalar)
        with torch.serialization.safe_globals(safe):
            return torch.load(path, map_location=map_location, weights_only=True)


# --------------------------------------------------------------------------- #
# Feature extraction for raw recordings (the 11 sequence channels only)
# --------------------------------------------------------------------------- #
GYRO_ALIASES = [["gyro_x", "GyroX(deg/s)", "GyroX"],
                ["gyro_y", "GyroY(deg/s)", "GyroY"],
                ["gyro_z", "GyroZ(deg/s)", "GyroZ"]]
LIN_ALIASES = ["lin_acc_x", "lin_acc_y", "lin_acc_z"]
RAW_ALIASES = [["AccX(g)", "AccX", "acc_x"],
               ["AccY(g)", "AccY", "acc_y"],
               ["AccZ(g)", "AccZ", "acc_z"]]
ANGLE_ALIASES = [["angle_x", "AngleX(deg)", "AngleX"],
                 ["angle_y", "AngleY(deg)", "AngleY"],
                 ["angle_z", "AngleZ(deg)", "AngleZ"]]
SAMPLE_RATE = 200.0

SEQ_CHANNELS = ["lin_acc_x", "lin_acc_y", "lin_acc_z", "gyro_x", "gyro_y", "gyro_z",
                "lin_acc_mag", "gyro_mag", "axis_proj", "jerk_mag", "gyro_rate_mag"]


def _find(cols: List[str], aliases: List[str]):
    for a in aliases:
        if a in cols:
            return True
    return False


def _column(cols: List[str], aliases: List[str]):
    for a in aliases:
        if a in cols:
            return a
    return None


def read_csv_columns(path) -> tuple[dict, int]:
    """Read a small CSV into {column: np.ndarray} using only the stdlib."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    data = {name: np.empty(len(rows), dtype=np.float64) for name in header}
    for i, row in enumerate(rows):
        for name, cell in zip(header, row):
            try:
                data[name][i] = float(cell)
            except (TypeError, ValueError):
                data[name][i] = np.nan
    return data, len(rows)


def sequence_from_raw(path, n_timesteps: int = 400) -> np.ndarray:
    """
    Turn one raw 6-axis recording into the 11-channel sequence tensor.

    Needs the gyro axes plus either gravity-free linear acceleration
    (``lin_acc_x/y/z`` in g) or raw acceleration (``AccX/Y/Z(g)``) with
    orientation angles (``AngleX/Y/Z(deg)``), from which gravity is removed.

    Note: this reproduces only the channels the network consumes, not the upstream
    de-spiking / denoising, so a raw recording scores lower than the table numbers.
    """
    df, n = read_csv_columns(path)
    cols = list(df)
    if not all(_find(cols, a) for a in GYRO_ALIASES):
        raise KeyError("need the gyro axes (deg/s): gyro_x/y/z or GyroX/Y/Z(deg/s)")

    gyro = [df[_column(cols, a)] for a in GYRO_ALIASES]
    lin = [_column(cols, [a]) for a in LIN_ALIASES]
    if all(c is not None for c in lin):
        acc = [df[c] for c in lin]
    else:
        raw = [_column(cols, a) for a in RAW_ALIASES]
        ang = [_column(cols, a) for a in ANGLE_ALIASES]
        if any(c is None for c in raw) or any(c is None for c in ang):
            raise KeyError("need either lin_acc_x/y/z (g, gravity removed) or "
                           "AccX/Y/Z(g) plus AngleX/Y/Z(deg)")
        rx = np.deg2rad(df[ang[0]])
        ry = np.deg2rad(df[ang[1]])
        g = [-np.sin(ry), np.sin(rx) * np.cos(ry), np.cos(rx) * np.cos(ry)]
        acc = [df[raw[i]] - g[i] for i in range(3)]

    x = np.stack(list(acc) + list(gyro), axis=1).astype(np.float64)
    for key in ("ProgramRuntime(s)", "t", "time"):
        if key in df:
            t = df[key]
            break
    else:
        t = np.arange(len(x), dtype=np.float64)

    order = np.argsort(t, kind="stable")
    t, x = t[order], x[order]
    keep = np.concatenate(([True], np.diff(t) > 0))
    t, x = t[keep], x[keep]
    x[:, :3] -= x[:, :3].mean(axis=0, keepdims=True)
    grid = np.linspace(t[0], t[-1], n_timesteps)
    x = np.stack([np.interp(grid, t, x[:, c]) for c in range(6)], axis=1)

    lin_a, w = x[:, :3], x[:, 3:6]
    am = np.linalg.norm(lin_a, axis=1)
    wm = np.linalg.norm(w, axis=1)
    dt = 1.0 / SAMPLE_RATE
    jm = np.linalg.norm(np.gradient(lin_a, dt, axis=0), axis=1)
    dm = np.linalg.norm(np.gradient(w, dt, axis=0), axis=1)

    act = (am > max(0.02, 0.15 * np.percentile(am, 95))) | \
          (wm > max(3.0, 0.15 * np.percentile(wm, 95)))
    if act.sum() < 8:
        act[:] = True
    centred = lin_a - lin_a[act].mean(axis=0)
    axis = np.linalg.svd(centred[act], full_matrices=False)[2][0]
    p = centred @ axis
    if p[np.argmax(np.abs(p))] < 0:
        p = -p

    out = np.stack([lin_a[:, 0], lin_a[:, 1], lin_a[:, 2],
                    w[:, 0], w[:, 1], w[:, 2], am, wm, p, jm, dm], axis=1)
    return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class GestureClassifier:
    """Loads one `.pth` once, then classifies any number of gesture windows."""

    def __init__(self, ckpt_path, device: str = "auto"):
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {self.ckpt_path}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        b = load_checkpoint(self.ckpt_path, map_location=self.device)
        self.cfg = b["cfg"]
        self.model = build_model(self.cfg).to(self.device)
        self.model.load_state_dict(b["model_state"])
        self.model.eval()

        self.classes = list(b["classes"])
        self.class_ids = list(b["class_ids"])
        self.seq_channels = list(b["seq_channels"])
        self.glob_features = list(b["glob_features"])
        self.seq_len = int(b["seq_len"])
        self.use_global = bool(self.cfg.get("use_global", True))
        self.seq_mean = np.asarray(b["seq_mean"], dtype=np.float32)
        self.seq_std = np.asarray(b["seq_std"], dtype=np.float32)
        self.glob_mean = np.asarray(b["glob_mean"], dtype=np.float32)
        self.glob_std = np.asarray(b["glob_std"], dtype=np.float32)
        self.meta = b["meta"]

    # ------------------------------------------------------------------ #
    def _prep_seq(self, seq: np.ndarray) -> np.ndarray:
        seq = np.asarray(seq, dtype=np.float32)
        c = len(self.seq_channels)
        if seq.ndim != 2:
            raise ValueError("sequence must be a 2-D array")
        if seq.shape[1] != c and seq.shape[0] == c:
            seq = seq.T
        if seq.shape[1] != c:
            raise ValueError(f"sequence: expected {c} channels "
                             f"({', '.join(self.seq_channels)}), got {seq.shape[1]}")
        if not np.isfinite(seq).all():
            raise ValueError("sequence contains NaN/Inf")
        if seq.shape[0] != self.seq_len:
            idx = np.linspace(0, len(seq) - 1, self.seq_len)
            seq = np.stack([np.interp(idx, np.arange(len(seq)), seq[:, k])
                            for k in range(c)], axis=1).astype(np.float32)
        return ((seq - self.seq_mean) / self.seq_std).T        # [C, T]

    def _prep_glob(self, glob: np.ndarray | None) -> np.ndarray | None:
        if not self.use_global:
            return None
        if glob is None:
            return np.zeros((1, self.glob_mean.size), dtype=np.float32)
        g = np.asarray(glob, dtype=np.float32).reshape(1, -1)
        if g.shape[1] != self.glob_mean.size:
            raise ValueError(f"window features: expected {self.glob_mean.size}, "
                             f"got {g.shape[1]}")
        return np.clip((g - self.glob_mean) / self.glob_std, -8.0, 8.0)

    @torch.no_grad()
    def predict_features(self, seq, glob=None, topk: int = 3) -> dict:
        sq = self._prep_seq(seq)
        gb = self._prep_glob(glob)
        xb = torch.from_numpy(sq[None]).to(self.device)
        gbt = None if gb is None else torch.from_numpy(gb).to(self.device)
        out = self.model(xb, gbt)
        probs = torch.softmax(out["logits"], -1)[0].cpu().numpy()
        order = np.argsort(probs)[::-1][:max(1, min(topk, len(self.classes)))]
        return {
            "label": self.classes[int(order[0])],
            "confidence": float(probs[order[0]]),
            "topk": [{"label": self.classes[int(i)], "proba": float(probs[i])}
                     for i in order],
            "experts": [{"expert": int(i), "weight": float(w)}
                        for i, w in zip(out["expert_idx"][0].cpu().numpy(),
                                        out["gates"][0].cpu().numpy())],
            "degraded_missing_glob": bool(self.use_global and glob is None),
        }

    def predict_raw_csv(self, path, topk: int = 3) -> dict:
        res = self.predict_features(sequence_from_raw(path, self.seq_len),
                                    None, topk=topk)
        res["source"] = str(path)
        return res

    def predict_npz(self, path, topk: int = 3) -> dict:
        z = np.load(path, allow_pickle=False)
        keys = list(z.keys())
        seq = z["seq"] if "seq" in keys else z[keys[0]]
        glob = z["glob"] if "glob" in keys else None
        res = self.predict_features(seq, glob, topk=topk)
        res["source"] = str(path)
        return res

    # ------------------------------------------------------------------ #
    def _load_tables(self, data_dir):
        """Read the 11 feature tables (needs pandas)."""
        if getattr(self, "_tables", None) is None:
            import pandas as pd
            d = Path(data_dir)

            def block(fname, prefixes):
                df = pd.read_csv(d / fname)
                cols = []
                for p in prefixes:
                    cols += [f"{p}_{i:04d}" for i in range(self.seq_len)]
                return df[cols].to_numpy(dtype=np.float32).reshape(
                    len(df), len(prefixes), self.seq_len)

            seq = np.concatenate([
                block("seq_lin_acc.csv", ["lin_acc_x", "lin_acc_y", "lin_acc_z"]),
                block("seq_gyro.csv", ["gyro_x", "gyro_y", "gyro_z"]),
                block("seq_magnitude.csv", ["lin_acc_mag", "gyro_mag"]),
                block("seq_axis_projection.csv", ["axis_proj"]),
                block("seq_jerk.csv", ["jerk_mag"]),
                block("seq_gyro_rate.csv", ["gyro_rate_mag"]),
            ], axis=1)
            frames = []
            for f in ("global_scalars.csv", "global_events.csv", "global_stage4.csv"):
                frames.append(pd.read_csv(d / f).drop(columns=["MovementId"]))
            glob = pd.concat(frames, axis=1)
            glob = glob.drop(columns=[c for c in ("win_mode", "pad_head_n", "pad_tail_n")
                                      if c in glob.columns])
            labels = pd.read_csv(d / "global_scalars.csv",
                                 usecols=["MovementId"])["MovementId"].to_numpy()
            self._tables = (seq, glob.to_numpy(dtype=np.float32), labels)
        return self._tables

    def predict_index(self, data_dir, index: int, topk: int = 3) -> dict:
        seq, glob, labels = self._load_tables(data_dir)
        res = self.predict_features(seq[index], glob[index] if self.use_global else None,
                                    topk=topk)
        mid = int(labels[index])
        res["movement_id"] = mid
        res["true_label"] = self.classes[self.class_ids.index(mid)] \
            if mid in self.class_ids else None
        res["source"] = f"row {index}"
        return res

    def benchmark(self, n: int = 200) -> dict:
        x = torch.randn(1, len(self.seq_channels), self.seq_len).to(self.device)
        g = torch.randn(1, self.glob_mean.size).to(self.device) if self.use_global else None
        with torch.no_grad():
            for _ in range(10):
                self.model(x, g)
            times = []
            for _ in range(n):
                t0 = time.perf_counter()
                self.model(x, g)
                times.append((time.perf_counter() - t0) * 1000.0)
        times = np.asarray(times)
        return {"device": str(self.device), "n": n,
                "median_ms": float(np.median(times)),
                "mean_ms": float(times.mean()),
                "p95_ms": float(np.percentile(times, 95))}


# --------------------------------------------------------------------------- #
def print_result(res: dict) -> None:
    print(f"  source      : {res.get('source', '(array)')}")
    if res.get("true_label"):
        ok = "CORRECT" if res["true_label"] == res["label"] else "WRONG"
        print(f"  ground truth: {res['true_label']}   [{ok}]")
    print(f"  prediction  : {res['label']}   (confidence {res['confidence']*100:.2f}%)")
    print("  top-k       :")
    for i, item in enumerate(res["topk"], 1):
        bar = "#" * int(round(item["proba"] * 30))
        print(f"    {i}. {item['label']:<14s} {item['proba']*100:6.2f}%  {bar}")
    if res.get("experts"):
        print("  experts     : " + " + ".join(
            f"E{e['expert']}({e['weight']:.2f})" for e in res["experts"]))
    if res.get("degraded_missing_glob"):
        print("  note        : window-level features missing -> training mean used;\n"
              "                prefer a checkpoint trained without them (moe_seqonly_best.pth)")
    print()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Standalone MoE gesture inference")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data", help="directory with the 11 feature tables (--index/--dir)")
    p.add_argument("--index", type=int, help="row index into the feature tables")
    p.add_argument("--dir", action="store_true", help="sweep the tables (use --limit)")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--npz", help=".npz with 'seq' [11,400] and optional 'glob' [382]")
    p.add_argument("--raw-csv", help="raw 6-axis recording")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--json", action="store_true")
    p.add_argument("--benchmark", type=int, default=0, metavar="N")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)

    clf = GestureClassifier(args.ckpt, device=args.device)
    if not args.json:
        print(f"checkpoint : {clf.ckpt_path.name}")
        print(f"device     : {clf.device}")
        print(f"model      : MoE experts={clf.cfg['n_experts']} top_k={clf.cfg['top_k']} "
              f"window-features={'on' if clf.use_global else 'off'}  "
              f"params={sum(p.numel() for p in clf.model.parameters()):,}")
        print(f"classes    : {', '.join(clf.classes)}")
        print(f"trained on : split={clf.meta['split']}  "
              f"test acc={clf.meta['test_acc']:.4f}  macro F1={clf.meta['test_macro_f1']:.4f}\n")

    if args.benchmark:
        b = clf.benchmark(args.benchmark)
        print(json.dumps(b, indent=2) if args.json else
              f"latency over {b['n']} runs on {b['device']}: median {b['median_ms']:.3f} ms "
              f"| mean {b['mean_ms']:.3f} ms | p95 {b['p95_ms']:.3f} ms")
        return 0

    if args.dir:
        if not args.data:
            p.error("--dir needs --data <features dir>")
        seq, glob, labels = clf._load_tables(args.data)
        idx = np.unique(np.linspace(0, len(labels) - 1,
                                    min(args.limit, len(labels))).astype(int))
        correct, results = 0, []
        for i in idx:
            r = clf.predict_index(args.data, int(i), topk=args.topk)
            results.append(r)
            correct += int(r["label"] == r["true_label"])
            if not args.json:
                print_result(r)
        acc = correct / len(idx)
        if args.json:
            print(json.dumps({"results": results, "accuracy": acc},
                             indent=2, ensure_ascii=False))
        else:
            print(f"accuracy on {len(idx)} windows: {correct}/{len(idx)} = {acc:.4f}")
        return 0

    if args.raw_csv:
        res = clf.predict_raw_csv(args.raw_csv, topk=args.topk)
    elif args.npz:
        res = clf.predict_npz(args.npz, topk=args.topk)
    elif args.index is not None:
        if not args.data:
            p.error("--index needs --data <features dir>")
        res = clf.predict_index(args.data, args.index, topk=args.topk)
    else:
        p.error("nothing to predict: pass --index, --npz, --raw-csv or --dir")

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print_result(res)
        print(f"RESULT: {res['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
