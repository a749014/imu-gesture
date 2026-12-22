"""WritingRing cleaned dataset loader / preprocessing for trajectory reconstruction.

Layout (see Desktop/README.md)::

    data/user_{i}/{action}/{n}_{x,y,mask,timestamp,board}.npy

Per sample:
    x     (T, 6) float32  linear acceleration xyz (gravity removed) + gyro xyz
    y     (T, 2) float32  metric displacement target, zeroed at each stroke start
    mask  (T,)   int      1 where the finger touches the pad (contact)
    ts    (T,)   float64  microsecond timestamps (~200.9 Hz)
    board (T, 2) float32  touchpad normalised coordinates (reference only)

The regression target is the fingertip velocity v[t] = dy/dt over contact
frames; positions are recovered by integrating v (WritingRing Sec. 5.3).
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

CHANNELS = ("lin_acc_x", "lin_acc_y", "lin_acc_z", "gyro_x", "gyro_y", "gyro_z")


@dataclass
class Sample:
    """One recording with its velocity target."""

    user: str
    action: int
    sid: int
    x: np.ndarray          # (T, 6) raw IMU features
    y: np.ndarray          # (T, 2) displacement target (m), per-stroke zeroed
    mask: np.ndarray       # (T,)  bool, contact frames
    vel: np.ndarray        # (T, 2) velocity target (m/s)
    vel_mask: np.ndarray   # (T,)  bool, frames with a usable velocity target
    dt: float              # seconds per frame


def scan_samples(root: str) -> List[Dict]:
    """List every sample under ``root`` in a deterministic order."""
    out = []
    users = sorted(
        (d for d in os.listdir(root) if d.startswith("user_")),
        key=lambda s: int(s.split("_")[-1]))
    for u in users:
        udir = os.path.join(root, u)
        for a in sorted(os.listdir(udir), key=int):
            adir = os.path.join(udir, a)
            for f in sorted(glob.glob(os.path.join(adir, "*_x.npy")),
                            key=lambda p: int(os.path.basename(p).split("_")[0])):
                prefix = f[:-len("_x.npy")]
                out.append({"user": u, "action": int(a),
                            "id": int(os.path.basename(prefix).split("_")[0]),
                            "prefix": prefix})
    return out


def velocity_target(y: np.ndarray, mask: np.ndarray, dt: float):
    """Velocity target from displacement, valid only around contact frames.

    Central difference where both neighbours are contact, otherwise a
    one-sided difference inside the stroke, zero elsewhere.
    """
    T = len(y)
    back = np.zeros((T, 2), np.float32)
    fwd = np.zeros((T, 2), np.float32)
    back[1:] = (y[1:] - y[:-1]) / dt
    fwd[:-1] = (y[1:] - y[:-1]) / dt
    prev_ok = np.zeros(T, bool)
    next_ok = np.zeros(T, bool)
    prev_ok[1:] = mask[:-1] & mask[1:]
    next_ok[:-1] = mask[:-1] & mask[1:]
    both = prev_ok & next_ok
    v = np.where(both[:, None], 0.5 * (back + fwd),
                 np.where(next_ok[:, None], fwd, back)).astype(np.float32)
    vm = prev_ok | next_ok
    return v, vm


def load_sample(meta: Dict) -> Sample:
    """Load one sample and compute its velocity target."""
    p = meta["prefix"]
    x = np.load(p + "_x.npy").astype(np.float32)
    y = np.load(p + "_y.npy").astype(np.float32)
    mask = np.load(p + "_mask.npy").astype(bool)
    ts = np.load(p + "_timestamp.npy").astype(np.float64)
    dt = float(np.median(np.diff(ts))) * 1e-6
    vel, vm = velocity_target(y, mask, dt)
    return Sample(meta["user"], meta["action"], meta["id"], x, y, mask, vel, vm, dt)


def load_all(root: str, min_align_score: float = 0.0) -> List[Sample]:
    """Load all samples into memory (the cleaned set is ~0.4 GB).

    When ``min_align_score`` > 0, samples whose raw-processing alignment
    score (``process_log.json`` next to the data, written by
    ``wr_process_raw.py``) is below the threshold are dropped.  Log entries
    are matched by their ``user/action/id`` tail so raw and clean roots may
    differ.
    """
    scores: Dict[str, float] = {}
    log_path = os.path.join(root, "process_log.json")
    if min_align_score > 0 and os.path.exists(log_path):
        import json

        with open(log_path, encoding="utf-8") as f:
            for e in json.load(f):
                if "error" not in e and "prefix" in e:
                    key = os.path.normpath(e["prefix"])
                    key = os.path.sep.join(key.split(os.path.sep)[-3:])
                    scores[key] = float(e.get("align_score", 1.0))
    out = []
    for m in scan_samples(root):
        key = os.path.sep.join(os.path.normpath(
            m["prefix"]).split(os.path.sep)[-3:])
        if key in scores and scores[key] < min_align_score:
            continue
        out.append(load_sample(m))
    return out


@dataclass
class Scaler:
    """Per-channel input mean/std and global velocity scale."""

    x_mean: np.ndarray
    x_std: np.ndarray
    vel_std: float

    def to_dict(self):
        return {"x_mean": self.x_mean.tolist(), "x_std": self.x_std.tolist(),
                "vel_std": float(self.vel_std)}

    @classmethod
    def from_dict(cls, d):
        return cls(np.asarray(d["x_mean"], np.float32),
                   np.asarray(d["x_std"], np.float32), float(d["vel_std"]))


def fit_scaler(samples: List[Sample]) -> Scaler:
    """Compute input stats and velocity scale from training samples only."""
    xs = np.concatenate([s.x for s in samples], axis=0)
    x_mean = xs.mean(0).astype(np.float32)
    x_std = (xs.std(0) + 1e-6).astype(np.float32)
    vs = np.concatenate([s.vel[s.vel_mask] for s in samples], axis=0)
    vel_std = float(vs.std() + 1e-8)
    return Scaler(x_mean, x_std, vel_std)


def split_samples(samples: List[Sample], seed: int = 42,
                  ratios=(0.7, 0.1, 0.2)):
    """Random sample-level 70/10/20 train/val/test split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(samples))
    n = len(samples)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    tr = [samples[i] for i in sorted(idx[:n_tr])]
    va = [samples[i] for i in sorted(idx[n_tr:n_tr + n_va])]
    te = [samples[i] for i in sorted(idx[n_tr + n_va:])]
    return tr, va, te


def pad_or_crop(arr_list, seg_len: int, start: int = None, left_pad: bool = True):
    """Cut a fixed-length window.

    Shorter samples are zero-padded (on the left by default, like the paper);
    longer samples are cropped at ``start`` (centred when ``start`` is None).
    ``arr_list`` holds arrays sharing the first (time) dimension; entries may
    be None. Returns arrays of length ``seg_len``.
    """
    T = arr_list[0].shape[0]
    if T >= seg_len:
        if start is None:
            start = (T - seg_len) // 2
        return [a[start:start + seg_len] for a in arr_list]
    pad = seg_len - T
    out = []
    for a in arr_list:
        shape = (pad,) + a.shape[1:]
        zeros = np.zeros(shape, dtype=a.dtype)
        out.append(np.concatenate([zeros, a], axis=0) if left_pad
                   else np.concatenate([a, zeros], axis=0))
    return out


class SegmentDataset(Dataset):
    """Fixed-length training/eval segments (paper: 15000 frames).

    Training: a fresh random crop offset every epoch (``set_epoch``), zero
    left-padding for short samples. Val/test: centred crop, deterministic.
    """

    def __init__(self, samples: List[Sample], scaler: Scaler,
                 seg_len: int = 15000, train: bool = False, seed: int = 0):
        self.samples = samples
        self.scaler = scaler
        self.seg_len = seg_len
        self.train = train
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        T = len(s.x)
        start = None
        if self.train and T > self.seg_len:
            rng = np.random.default_rng(self.seed + 100003 * self.epoch + i)
            start = int(rng.integers(0, T - self.seg_len + 1))
        x, y, m, v, vm = pad_or_crop(
            [s.x, s.y, s.mask.astype(np.float32)[:, None],
             s.vel, s.vel_mask.astype(np.float32)[:, None]],
            self.seg_len, start=start)
        xn = (x - self.scaler.x_mean) / self.scaler.x_std
        vn = v / self.scaler.vel_std
        # valid velocity frames: contact frames with a target
        loss_mask = (m[:, 0] > 0.5) & (vm[:, 0] > 0.5)
        return (torch.from_numpy(xn.T.copy()),      # (6, L)
                torch.from_numpy(vn.T.copy()),      # (2, L)
                torch.from_numpy(loss_mask),        # (L,)
                i)