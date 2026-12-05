from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, k: int, pool: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, padding=k // 2)
        self.bn = nn.BatchNorm1d(cout)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.act(self.bn(self.conv(x))))


class IMUNet(nn.Module):
    """1D-CNN 提局部动作特征 + 双向 GRU 建时序上下文 + 全局池化分类。

    输入 (B, 6, W)，输出 (B, num_classes)。约 8 万参数，CPU 单窗口推理 ~1 ms。
    """

    def __init__(self, num_classes: int = 9, in_ch: int = 6, hidden: int = 64, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_ch, 32, 5),
            ConvBlock(32, 64, 5, pool=2),
            ConvBlock(64, hidden, 3, pool=2),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features(x)                 # (B, C, T)
        seq = f.transpose(1, 2)              # (B, T, C)
        out, _ = self.gru(seq)               # (B, T, 2H)
        last = torch.cat([out[:, -1, : self.gru.hidden_size],
                          out[:, 0, self.gru.hidden_size:]], dim=1)
        pooled = out.mean(dim=1)             # (B, 2H)
        z = torch.cat([last, pooled], dim=1)
        return self.head(self.drop(z))


def build_model(num_classes: int, **kwargs) -> IMUNet:
    return IMUNet(num_classes=num_classes, **kwargs)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg_dict: dict,
    mean: np.ndarray,
    std: np.ndarray,
    extra: dict | None = None,
) -> None:
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_ch": model.features[0].conv.in_channels,
            "config": cfg_dict,
            "mean": np.asarray(mean, dtype=np.float32),
            "std": np.asarray(std, dtype=np.float32),
            "extra": extra or {},
        },
        path,
    )


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(len(ckpt["config"]["gestures"]), in_ch=ckpt.get("in_ch", 6))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {"model": model, "ckpt": ckpt}
