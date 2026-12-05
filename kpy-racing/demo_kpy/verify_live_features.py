"""Verify the live feature extractor against the shipped feature bundle.

Two checks are performed:

1. Reconstruct the internal signal dict from ``web/sample_features.zip`` and
   recompute the 382 global features with :mod:`model.live_features`. They must
   match the CSVs produced by the offline training pipeline.
2. Push a synthetic 2 s window through :func:`extract_window_features` and the
   ResNet-1D checkpoint to confirm the live path returns finite model inputs.

Run with the conda ``webmanager`` interpreter:
    python verify_live_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))

from imu_model import load_checkpoint, load_feature_bundle, normalize_inputs  # noqa: E402
from live_features import (  # noqa: E402
    default_config,
    event_features,
    extract_window_features,
    global_features,
    mask_segments,
    principal_axis,
    remove_gravity,
    stage_features,
)


def signals_from_bundle_row(seq, seq_names, row):
    """Rebuild the training signal dict from one feature row.

    Parameters:
        seq: ``(N, 22, 400)`` sequence tensor from the feature bundle.
        seq_names: The 22 channel names.
        row: Row index to rebuild.

    Returns:
        Dict shaped like :func:`build_signals` output.

    Example:
        sig = signals_from_bundle_row(seq, names, 0)
    """
    channel = {name: seq[row, i] for i, name in enumerate(seq_names)}
    a_lin = np.stack([channel["lin_acc_x"], channel["lin_acc_y"], channel["lin_acc_z"]], axis=1)
    gyro = np.stack([channel["gyro_x"], channel["gyro_y"], channel["gyro_z"]], axis=1)
    ang_rel = np.stack(
        [channel["angle_rel_x"], channel["angle_rel_y"], channel["angle_rel_z"]], axis=1
    )
    jerk = np.stack([channel["jerk_x"], channel["jerk_y"], channel["jerk_z"]], axis=1)
    gyro_rate = np.stack(
        [channel["gyro_rate_x"], channel["gyro_rate_y"], channel["gyro_rate_z"]], axis=1
    )
    active = channel["active_mask"] > 0.5
    valid = channel["loss_mask"] < 0.5
    axis_dir, axis_ratio = principal_axis(a_lin, active)
    return {
        "a_lin": a_lin,
        "gyro": gyro,
        "ang_rel": ang_rel,
        "acc_mag": channel["lin_acc_mag"],
        "gyro_mag": channel["gyro_mag"],
        "jerk": jerk,
        "jerk_mag": channel["jerk_mag"],
        "gyro_rate": gyro_rate,
        "gyro_rate_mag": channel["gyro_rate_mag"],
        "p": channel["axis_proj"],
        "axis_dir": axis_dir,
        "axis_ratio": axis_ratio,
        "active": active,
        "valid": valid,
        "segs": mask_segments(active),
        "mode": "stretch",
        "head": 0,
        "tail": 0,
    }


def rebuild_globals(sig, cfg, global_names):
    """Compute the 382 global features in checkpoint order.

    Parameters:
        sig: Reconstructed signal dict.
        cfg: Runtime configuration.
        global_names: Prefixed names from the checkpoint.

    Returns:
        ``(382,)`` float array.

    Example:
        values = rebuild_globals(sig, default_config(), glob_names)
    """
    lookup = {}
    for name, value in global_features(sig, cfg["fs"], cfg).items():
        lookup[f"global_scalars::{name}"] = value
    for name, value in event_features(sig, cfg["fs"], cfg["peaks"]).items():
        lookup[f"global_events::{name}"] = value
    for name, value in stage_features(sig, cfg["fs"], cfg).items():
        lookup[f"global_stage4::{name}"] = value
    return np.asarray([lookup[name] for name in global_names], dtype=float)


def synthetic_raw_window(fs=200.0, win_sec=2.0, seed=0):
    """Create a plausible raw 2 s gesture window for pipeline smoke tests.

    Parameters:
        fs: Sampling rate in Hz.
        win_sec: Window length in seconds.
        seed: RNG seed for the measurement noise.

    Returns:
        ``(acc, gyro, ang)`` arrays of shape ``(n, 3)`` in g, deg/s and deg.

    Example:
        acc, gyro, ang = synthetic_raw_window()
    """
    rng = np.random.default_rng(seed)
    n = int(round(fs * win_sec))
    t = np.arange(n) / fs
    envelope = np.sin(np.pi * np.clip(t / win_sec, 0.0, 1.0)) ** 2
    roll = 18.0 * envelope * np.sin(2 * np.pi * 1.2 * t)
    pitch = 12.0 * envelope * np.cos(2 * np.pi * 0.9 * t)
    yaw = 25.0 * envelope * np.sin(2 * np.pi * 0.6 * t)
    ang = np.stack([roll, pitch, yaw], axis=1)

    linear = np.stack(
        [
            0.8 * envelope * np.sin(2 * np.pi * 1.5 * t),
            0.6 * envelope * np.cos(2 * np.pi * 1.1 * t),
            0.4 * envelope * np.sin(2 * np.pi * 0.8 * t),
        ],
        axis=1,
    )
    gravity_body = remove_gravity(np.zeros((n, 3)), ang, 1.0)
    acc = linear - gravity_body
    acc += rng.normal(0.0, 0.01, acc.shape)
    gyro = np.stack(
        [
            np.gradient(roll, 1.0 / fs),
            np.gradient(pitch, 1.0 / fs),
            np.gradient(yaw, 1.0 / fs),
        ],
        axis=1,
    )
    gyro += rng.normal(0.0, 0.2, gyro.shape)
    return acc, gyro, ang


def main() -> int:
    """Run both checks and return a process exit code."""
    cfg = default_config()
    model, ckpt = load_checkpoint(ROOT / "models" / "best_resnet1d_imu.pth", "cpu")
    seq, glob, _labels, seq_names, global_names = load_feature_bundle(
        ROOT / "web" / "sample_features.zip", require_labels=False
    )

    worst_rel = 0.0
    worst_abs = 0.0
    bad = 0
    for row in range(len(seq)):
        sig = signals_from_bundle_row(seq, seq_names, row)
        rebuilt = rebuild_globals(sig, cfg, global_names)
        ref = glob[row]
        diff = np.abs(rebuilt - ref)
        scale = np.maximum(np.abs(ref), 1.0)
        rel = diff / scale
        worst_abs = max(worst_abs, float(diff.max()))
        worst_rel = max(worst_rel, float(rel.max()))
        bad += int(np.sum((diff > 1e-5) & (rel > 2e-4)))
        if row == 0:
            top = np.argsort(-diff)[:5]
            for i in top:
                print(f"  row0 diff {global_names[i]}: rebuilt={rebuilt[i]:.8g} csv={ref[i]:.8g}")

    print(
        f"feature replay: max|diff|={worst_abs:.3g}, max relative={worst_rel:.3g}, "
        f"cells above tolerance={bad}"
    )

    # Round-trip the first real row through the live gravity-removal path:
    # rebuild raw acceleration by adding back the gravity vector, then feed it
    # to extract_window_features with denoising/bias disabled. The result must
    # reproduce the shipped sequence features.
    row = 0
    channel = {name: seq[row, i] for i, name in enumerate(seq_names)}
    a_lin_ref = np.stack(
        [channel["lin_acc_x"], channel["lin_acc_y"], channel["lin_acc_z"]], axis=1
    )
    gyro_ref = np.stack(
        [channel["gyro_x"], channel["gyro_y"], channel["gyro_z"]], axis=1
    )
    ang_rel = np.stack(
        [channel["angle_rel_x"], channel["angle_rel_y"], channel["angle_rel_z"]], axis=1
    )
    ang_abs = ang_rel + np.array([15.0, -8.0, 30.0])
    raw_acc = a_lin_ref - remove_gravity(np.zeros_like(a_lin_ref), ang_abs, 1.0)
    round_cfg = default_config()
    round_cfg["denoise"]["enabled"] = False
    round_cfg["preprocess"]["remove_gyro_bias"] = False
    live_seq, live_glob, meta = extract_window_features(
        raw_acc,
        gyro_ref,
        ang_abs,
        ckpt["sequence_channels"],
        ckpt["global_features"],
        cfg=round_cfg,
    )
    ref_channels = {name: seq[row, i] for i, name in enumerate(seq_names)}
    live_channels = {name: live_seq[i] for i, name in enumerate(seq_names)}
    # Derivative channels amplify the CSV's 6-significant-digit rounding by
    # 200 (per second), so the round-trip check focuses on the signals that
    # gravity removal actually produces, plus the 382 global features.
    core_names = [
        "lin_acc_x", "lin_acc_y", "lin_acc_z", "lin_acc_mag",
        "gyro_x", "gyro_y", "gyro_z",
        "angle_rel_x", "angle_rel_y", "angle_rel_z",
    ]
    seq_rel = max(
        float(np.max(np.abs(live_channels[name] - ref_channels[name])
                     / np.maximum(np.abs(ref_channels[name]), 1.0)))
        for name in core_names
    )
    glob_rel = float(
        np.max(np.abs(live_glob - glob[row]) / np.maximum(np.abs(glob[row]), 1.0))
    )
    print(
        f"gravity round-trip: core seq max rel={seq_rel:.3g}, "
        f"global max rel={glob_rel:.3g}, gravity={meta['gravity_by']}"
    )
    bad += int(seq_rel > 1e-5) + int(glob_rel > 1e-4)

    acc, gyro, ang = synthetic_raw_window()
    live_seq, live_glob, meta = extract_window_features(
        acc, gyro, ang, ckpt["sequence_channels"], ckpt["global_features"]
    )
    assert live_seq.shape == (22, 400), live_seq.shape
    assert live_glob.shape == (382,), live_glob.shape
    assert np.isfinite(live_seq).all() and np.isfinite(live_glob).all()
    stats = (
        np.asarray(ckpt["seq_mean"], np.float32).reshape(1, -1, 1),
        np.asarray(ckpt["seq_std"], np.float32).reshape(1, -1, 1),
        np.asarray(ckpt["global_mean"], np.float32).reshape(1, -1),
        np.asarray(ckpt["global_std"], np.float32).reshape(1, -1),
    )
    seq_norm, glob_norm = normalize_inputs(live_seq[None], live_glob[None], stats)
    with torch.inference_mode():
        probs = torch.softmax(
            model(torch.from_numpy(seq_norm), torch.from_numpy(glob_norm)), dim=1
        ).numpy()[0]
    classes = [int(x) for x in ckpt["classes"]]
    top = np.argsort(-probs)[:3]
    print(
        "live smoke prediction:",
        [(classes[i], round(float(probs[i]), 4)) for i in top],
        f"| gravity={meta['gravity_by']} active={meta['active_duration_s']:.2f}s",
    )

    ok = bad == 0 and worst_rel < 1e-3
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
