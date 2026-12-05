"""Tests for the feature-fusion data pipeline and model."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from imu_gesture.feature_extract import extract_global_features
from imu_gesture.features_data import (
    augment_window_sync,
    load_feature_table,
    select_feature_columns,
)
from imu_gesture.model import FusionNet, load_checkpoint, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "features"


def synthetic_window(seed: int = 0):
    """Build a finite, gesture-like 400-point window for unit tests."""
    rng = np.random.default_rng(seed)
    n = 400
    t = np.arange(n) / 200.0
    acc = np.zeros((n, 3), dtype=np.float32)
    gyro = np.zeros((n, 3), dtype=np.float32)
    acc[:, 0] = 0.25 * np.sin(2 * np.pi * 1.5 * t)
    acc[:, 1] = 0.10 * np.sin(2 * np.pi * 2.0 * t + 0.4)
    acc[:, 2] = 0.05 * np.cos(2 * np.pi * 1.0 * t)
    gyro[:, 2] = 60.0 * np.sin(2 * np.pi * 1.5 * t)
    gyro += rng.normal(0.0, 0.2, size=gyro.shape)
    ang = np.cumsum(gyro, axis=0) * (1.0 / 200.0)
    valid = np.ones(n, dtype=bool)
    return acc, gyro, ang.astype(np.float32), valid


class FeatureFusionTest(unittest.TestCase):
    def test_feature_columns_are_213(self):
        """The selected blocks must contain 153 + 60 columns."""
        if not (FEATURES / "global_scalars.csv").exists():
            self.skipTest("features/ not available")
        scalars = pd.read_csv(FEATURES / "global_scalars.csv", nrows=0)
        stages = pd.read_csv(FEATURES / "global_stage4.csv", nrows=0)
        stats, stage = select_feature_columns(scalars.columns, stages.columns)
        self.assertEqual(len(stats), 153)
        self.assertEqual(len(stage), 60)
        self.assertEqual(len(stats) + len(stage), 213)

    def test_extract_global_features_is_finite(self):
        """The extractor must return 213 finite scalars for a valid window."""
        acc, gyro, ang, valid = synthetic_window()
        feats = extract_global_features(acc, gyro, ang, valid)
        self.assertEqual(len(feats), 213)
        self.assertTrue(all(np.isfinite(value) for value in feats.values()))
        self.assertIn("am_rms", feats)
        self.assertIn("stage4_rms_am", feats)

    def test_feature_table_loads(self):
        """The real feature folder must load with row-aligned shapes."""
        if not (FEATURES / "seq_lin_acc.csv").exists():
            self.skipTest("features/ not available")
        table = load_feature_table(FEATURES)
        self.assertEqual(table.seq.shape, (2373, 400, 6))
        self.assertEqual(table.angle.shape, (2373, 400, 3))
        self.assertEqual(table.valid.shape, (2373, 400))
        self.assertEqual(table.global_features.shape, (2373, 213))
        self.assertEqual(len(table.columns), 213)
        self.assertEqual(table.n_classes, 10)

    def test_augmentation_keeps_shapes_and_masks(self):
        """Synchronized augmentation must preserve shapes and zero padding."""
        acc, gyro, ang, valid = synthetic_window()
        rng = np.random.default_rng(42)
        a, w, angle, v = augment_window_sync(acc, gyro, ang, valid, rng)
        self.assertEqual(a.shape, acc.shape)
        self.assertEqual(w.shape, gyro.shape)
        self.assertEqual(angle.shape, ang.shape)
        self.assertEqual(v.shape, valid.shape)
        self.assertEqual(v.dtype, np.bool_)
        self.assertTrue(np.all(a[~v] == 0))
        self.assertTrue(np.all(w[~v] == 0))

    def test_fusion_forward_shape(self):
        """FusionNet must accept paired sequence/global batches."""
        model = FusionNet(num_classes=10, in_ch=6, n_global=213)
        logits = model(torch.randn(3, 6, 400), torch.randn(3, 213))
        self.assertEqual(tuple(logits.shape), (3, 10))

    def test_fusion_checkpoint_roundtrip(self):
        """A saved fusion checkpoint must reproduce the same logits."""
        torch.manual_seed(0)
        model = FusionNet(num_classes=10, in_ch=6, n_global=213).eval()
        cfg = {
            "gestures": [
                {"name": f"g{i}", "label": f"g{i}"} for i in range(10)
            ]
        }
        seq_mean = np.zeros(6, dtype=np.float32)
        seq_std = np.ones(6, dtype=np.float32)
        glob_mean = np.zeros(213, dtype=np.float32)
        glob_std = np.ones(213, dtype=np.float32)
        clip_lo = -np.ones(213, dtype=np.float32)
        clip_hi = np.ones(213, dtype=np.float32)
        x_seq = torch.randn(2, 6, 400)
        x_glob = torch.randn(2, 213)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fusion.pt"
            save_checkpoint(
                path,
                model,
                cfg,
                seq_mean,
                seq_std,
                arch="fusion",
                n_global=213,
                global_columns=[f"f{i}" for i in range(213)],
                global_mean=glob_mean,
                global_std=glob_std,
                global_clip_lo=clip_lo,
                global_clip_hi=clip_hi,
            )
            restored = load_checkpoint(path)["model"]
            with torch.no_grad():
                expected = model(x_seq, x_glob)
                actual = restored(x_seq, x_glob)
            self.assertTrue(torch.allclose(expected, actual, atol=1e-6))

    def test_engine_loads_fusion_checkpoint(self):
        """The live engine must load a fusion checkpoint and build both inputs."""
        if not (FEATURES / "global_scalars.csv").exists():
            self.skipTest("features/ not available")
        from imu_gesture.config import load_config
        from imu_gesture.engine import RecognitionEngine

        table = load_feature_table(FEATURES)
        cfg = load_config(ROOT / "config/gestures.json")
        cfg.window_size = 400
        cfg.sample_rate = 200
        cfg.accel_unit = "g"
        cfg.gyro_unit = "deg"
        cfg.gravity_compensation = False
        model = FusionNet(
            num_classes=10, in_ch=6, n_global=len(table.columns)
        ).eval()
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            save_checkpoint(
                run_dir / "model.pt",
                model,
                cfg.to_dict(),
                np.zeros(6, dtype=np.float32),
                np.ones(6, dtype=np.float32),
                arch="fusion",
                n_global=len(table.columns),
                global_columns=table.columns,
                global_mean=np.zeros(len(table.columns), dtype=np.float32),
                global_std=np.ones(len(table.columns), dtype=np.float32),
                global_clip_lo=np.full(len(table.columns), -1e6, dtype=np.float32),
                global_clip_hi=np.full(len(table.columns), 1e6, dtype=np.float32),
            )
            engine = RecognitionEngine(run_dir, ROOT / "config/gestures.json")
            window = np.concatenate(
                [
                    table.seq[0, :, :3] * 9.80665,
                    table.seq[0, :, 3:] * np.pi / 180.0,
                ],
                axis=1,
            ).astype(np.float32)
            x_seq, x_glob = engine._prepare_fusion(window)
            self.assertEqual(tuple(x_seq.shape), (1, 6, 400))
            self.assertEqual(tuple(x_glob.shape), (1, len(table.columns)))
            probs = engine._predict(window)
            self.assertEqual(probs.shape, (10,))
            self.assertTrue(np.isfinite(probs).all())

            engine.reset()
            engine.push(
                window,
                gravity_removed=True,
                angles_deg=np.zeros((400, 3), dtype=np.float32),
            )
            self.assertIsNotNone(engine.last_probs)
            self.assertEqual(engine.last_probs.shape, (10,))


if __name__ == "__main__":
    unittest.main()
