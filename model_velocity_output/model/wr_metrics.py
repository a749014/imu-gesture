"""Reconstruction evaluation for WritingRing Sec. 5.3.

Predicts velocity for a centred fixed-length window, integrates it per stroke
and compares with the ground-truth displacement:

    normalized error = mean_i || p_hat_i - p_i || / L

where ``L`` is the diagonal of the stroke's bounding box (paper Sec. 5.3.3).
Absolute errors are reported in centimetres.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from wr_data import Sample, Scaler, pad_or_crop


def strokes_from_mask(mask: np.ndarray):
    """Return (start, end) index pairs of contiguous contact runs."""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


@torch.no_grad()
def predict_window(model: torch.nn.Module, sample: Sample, scaler: Scaler,
                   seg_len, device: str = "cuda"):
    """Run the model and return per-frame velocity in m/s.

    ``seg_len=None`` runs the full sample (streaming inference); an integer
    runs the centred fixed-length window used during training.

    Returns:
        (vel_pred (L, 2) m/s, y (L, 2), mask (L,) bool, vm (L,) bool,
         vel_gt (L, 2) m/s, dt).
    """
    if seg_len is None:
        x, y, v = sample.x, sample.y, sample.vel
        m = sample.mask.astype(np.float32)[:, None]
        vm = sample.vel_mask.astype(np.float32)[:, None]
    else:
        x, y, m, v, vm = pad_or_crop(
            [sample.x, sample.y, sample.mask.astype(np.float32)[:, None],
             sample.vel, sample.vel_mask.astype(np.float32)[:, None]],
            seg_len, start=None)
    xn = (x - scaler.x_mean) / scaler.x_std
    xt = torch.from_numpy(xn.T.copy())[None].to(device)
    vp = model(xt)[0].cpu().numpy() * scaler.vel_std
    return vp, y, m[:, 0] > 0.5, vm[:, 0] > 0.5, v, float(sample.dt)


def stroke_metrics(vel_pred: np.ndarray, y: np.ndarray, mask: np.ndarray,
                   dt: float, min_len: int = 8, min_diag: float = 0.005):
    """Per-stroke errors from integrated velocity.

    Returns a list of dicts with normalized error and absolute error (m).
    """
    rows = []
    for s, e in strokes_from_mask(mask):
        if e - s < min_len:
            continue
        gt = y[s:e] - y[s]
        diag = float(np.linalg.norm(gt.max(0) - gt.min(0)))
        if diag < min_diag:
            continue
        pred = np.cumsum(vel_pred[s:e], axis=0) * dt
        pred = pred - pred[0]
        err = np.linalg.norm(pred - gt, axis=1)
        rows.append({"start": int(s), "end": int(e),
                     "norm_err": float(err.mean() / diag),
                     "abs_err_m": float(err.mean()), "diag": diag})
    return rows


def summarize(errors: List[float]) -> Dict[str, float]:
    a = np.asarray(errors, dtype=float)
    if a.size == 0:
        return {}
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75)),
            "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
            "n": int(a.size)}


@torch.no_grad()
def evaluate(model: torch.nn.Module, samples: List[Sample], scaler: Scaler,
             seg_len, device: str = "cuda", batch: int = 8):
    """Evaluate reconstruction over a list of samples.

    ``seg_len=None`` evaluates full recordings; an integer uses the centred
    fixed-length window.

    Returns:
        dict with normalized-error and cm-error summaries, per-stroke rows and
        the overall frame-level velocity RMSE (m/s).
    """
    model.eval()
    norm_errs, abs_errs, rows = [], [], []
    vel_sq, vel_n = 0.0, 0
    for i in range(0, len(samples), batch):
        chunk = samples[i:i + batch]
        # batches are padded independently per sample for simplicity of metrics
        for s in chunk:
            vp, y, mask, vm, vgt, dt = predict_window(model, s, scaler, seg_len, device)
            rows_i = stroke_metrics(vp, y, mask, dt)
            for r in rows_i:
                r["user"], r["action"], r["sid"] = s.user, s.action, s.sid
            rows += rows_i
            norm_errs += [r["norm_err"] for r in rows_i]
            abs_errs += [r["abs_err_m"] for r in rows_i]
            valid = mask & vm
            if valid.any():
                d = vp[valid] - vgt[valid]
                vel_sq += float((d ** 2).sum())
                vel_n += int(valid.sum() * 2)
    out = {
        "norm_err": summarize(norm_errs),
        "abs_err_cm": {k: (v * 100 if k in ("mean", "median", "p25", "p75", "p90", "p95") else v)
                       for k, v in summarize(abs_errs).items()},
        "vel_rmse_mms": float(np.sqrt(vel_sq / max(vel_n, 1)) * 1000),
    }
    return out, rows