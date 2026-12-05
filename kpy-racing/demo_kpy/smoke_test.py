from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))
from imu_model import load_checkpoint, load_feature_bundle, normalize_inputs
from live_features import extract_window_features, remove_gravity

model, ckpt = load_checkpoint(ROOT / "models" / "best_resnet1d_imu.pth", "cpu")
seq, glob, labels, seq_names, glob_names = load_feature_bundle(
    ROOT / "web" / "sample_features.zip", require_labels=False
)
assert seq_names == ckpt["sequence_channels"]
assert glob_names == ckpt["global_features"]
stats = (
    np.asarray(ckpt["seq_mean"], np.float32).reshape(1, -1, 1),
    np.asarray(ckpt["seq_std"], np.float32).reshape(1, -1, 1),
    np.asarray(ckpt["global_mean"], np.float32).reshape(1, -1),
    np.asarray(ckpt["global_std"], np.float32).reshape(1, -1),
)
seq, glob = normalize_inputs(seq, glob, stats)
with torch.inference_mode():
    probs = torch.softmax(model(torch.from_numpy(seq), torch.from_numpy(glob)), dim=1).numpy()
pred = np.asarray(ckpt["classes"])[probs.argmax(axis=1)]
print(f"OK: loaded ResNet-1D; {len(pred)} sample rows predicted.")
print("Predicted MovementId:", pred.tolist())
print("Reference MovementId:", labels.tolist())

# Live path: a synthetic 2 s @ 200 Hz window must produce the exact model input
# shape and a finite prediction.
n = 400
t = np.arange(n) / 200.0
env = np.sin(np.pi * t / 2.0) ** 2
ang = np.stack([12 * env * np.sin(2 * np.pi * 1.2 * t),
                8 * env * np.cos(2 * np.pi * 0.9 * t),
                15 * env * np.sin(2 * np.pi * 0.6 * t)], axis=1)
linear = np.stack([0.6 * env * np.sin(2 * np.pi * 1.5 * t),
                   0.4 * env * np.cos(2 * np.pi * 1.1 * t),
                   0.3 * env * np.sin(2 * np.pi * 0.8 * t)], axis=1)
acc = linear - remove_gravity(np.zeros((n, 3)), ang, 1.0)
gyro = np.stack([np.gradient(ang[:, k], 1.0 / 200.0) for k in range(3)], axis=1)
live_seq, live_glob, meta = extract_window_features(
    acc, gyro, ang, ckpt["sequence_channels"], ckpt["global_features"]
)
assert live_seq.shape == (22, 400), live_seq.shape
assert live_glob.shape == (382,), live_glob.shape
assert np.isfinite(live_seq).all() and np.isfinite(live_glob).all()
live_seq, live_glob = normalize_inputs(live_seq[None], live_glob[None], stats)
with torch.inference_mode():
    live_probs = torch.softmax(model(torch.from_numpy(live_seq), torch.from_numpy(live_glob)), dim=1).numpy()[0]
print(
    "OK: live 2 s window ->",
    f"pred={int(np.asarray(ckpt['classes'])[live_probs.argmax()])}",
    f"conf={float(live_probs.max()):.3f}",
    f"gravity={meta['gravity_by']}",
)
