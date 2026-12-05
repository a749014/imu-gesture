import sys
from pathlib import Path
import torch
sys.path.insert(0, ".")
from imu_gesture.config import load_config
from imu_gesture.model import build_model, load_checkpoint

root = Path(".").resolve()
ck = torch.load(root/"runs/20261106-002746/model.pt", map_location="cpu", weights_only=False)
n_classes = len(ck["config"]["gestures"])
m = build_model(n_classes)
print("类别数:", n_classes, " 输入通道:", ck.get("in_ch"))
print("参数总量:", sum(p.numel() for p in m.parameters()))
print(m)
