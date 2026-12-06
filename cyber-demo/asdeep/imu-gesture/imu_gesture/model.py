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

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a sequence window into the 4H-dimensional context vector.

        Parameters:
            x: ``(B, C, T)`` input window.

        Returns:
            ``(B, 4H)`` tensor built from the forward last state, the backward
            last state and the temporal mean.

        Example:
            emb = model.encode(torch.randn(2, 6, 400))  # (2, 256)
        """
        f = self.features(x)                 # (B, C, T)
        seq = f.transpose(1, 2)              # (B, T, C)
        out, _ = self.gru(seq)               # (B, T, 2H)
        last = torch.cat([out[:, -1, : self.gru.hidden_size],
                          out[:, 0, self.gru.hidden_size:]], dim=1)
        pooled = out.mean(dim=1)             # (B, 2H)
        return torch.cat([last, pooled], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify one sequence window."""
        return self.head(self.drop(self.encode(x)))


class FusionNet(nn.Module):
    """Late fusion of a sequence encoder and a global-feature MLP.

    The sequence branch reuses :class:`IMUNet`'s convolutional/GRU encoder and
    produces a 256-dimensional embedding.  The global branch is an MLP over the
    213 offline statistics/angle/intensity + stage4 features.  The two
    embeddings are concatenated and classified with one linear head.

    Example:
        model = FusionNet(num_classes=10, in_ch=6, n_global=213)
        logits = model(torch.randn(2, 6, 400), torch.randn(2, 213))
    """

    def __init__(
        self,
        num_classes: int = 10,
        in_ch: int = 6,
        n_global: int = 213,
        hidden: int = 64,
        global_hidden: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.seq = IMUNet(num_classes, in_ch=in_ch, hidden=hidden, dropout=dropout)
        self.glob = nn.Sequential(
            nn.Linear(n_global, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, global_hidden),
            nn.BatchNorm1d(global_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )# MLP model
        self.head = nn.Linear(hidden * 4 + global_hidden, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x_seq: torch.Tensor, x_glob: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of paired sequence/global inputs.

        Parameters:
            x_seq: ``(B, 6, T)`` sequence windows.
            x_glob: ``(B, 213)`` global feature vectors.

        Returns:
            ``(B, num_classes)`` logits.

        Example:
            logits = model(torch.randn(4, 6, 400), torch.randn(4, 213))
        """
        seq_emb = self.seq.encode(x_seq)
        glob_emb = self.glob(x_glob)
        return self.head(self.drop(torch.cat([seq_emb, glob_emb], dim=1)))


def build_model(num_classes: int, **kwargs) -> IMUNet:
    return IMUNet(num_classes=num_classes, **kwargs)


def build_fusion_model(num_classes: int, **kwargs) -> FusionNet:
    """Build a :class:`FusionNet` with the configured class count."""
    return FusionNet(num_classes=num_classes, **kwargs)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    cfg_dict: dict,
    mean: np.ndarray,
    std: np.ndarray,
    extra: dict | None = None,
    *,
    arch: str = "imunet",
    n_global: int | None = None,
    global_columns: list[str] | None = None,
    global_mean: np.ndarray | None = None,
    global_std: np.ndarray | None = None,
    global_clip_lo: np.ndarray | None = None,
    global_clip_hi: np.ndarray | None = None,
) -> None:
    """Save a sequence-only or late-fusion checkpoint.

    Parameters:
        path: Destination file.
        model: ``IMUNet`` or ``FusionNet`` instance.
        cfg_dict: Serialized configuration dictionary.
        mean: Sequence-branch channel mean.
        std: Sequence-branch channel standard deviation.
        extra: Optional metadata dictionary.
        arch: ``"imunet"`` or ``"fusion"``.
        n_global: Global feature dimension (fusion only).
        global_columns: Global feature column names (fusion only).
        global_mean: Global feature mean (fusion only).
        global_std: Global feature standard deviation (fusion only).
        global_clip_lo: Global feature lower clip bound (fusion only).
        global_clip_hi: Global feature upper clip bound (fusion only).

    Example:
        save_checkpoint("model.pt", model, cfg.to_dict(), mean, std,
                        arch="fusion", n_global=213)
    """
    if arch == "fusion":
        in_ch = model.seq.features[0].conv.in_channels
    else:
        in_ch = model.features[0].conv.in_channels
    payload = {
        "state_dict": model.state_dict(),
        "arch": arch,
        "in_ch": in_ch,
        "config": cfg_dict,
        "mean": np.asarray(mean, dtype=np.float32),
        "std": np.asarray(std, dtype=np.float32),
        "extra": extra or {},
    }
    if arch == "fusion":
        payload.update(
            {
                "n_global": int(n_global or 0),
                "global_columns": list(global_columns or []),
                "global_mean": np.asarray(global_mean, dtype=np.float32),
                "global_std": np.asarray(global_std, dtype=np.float32),
                "global_clip_lo": np.asarray(global_clip_lo, dtype=np.float32),
                "global_clip_hi": np.asarray(global_clip_hi, dtype=np.float32),
            }
        )
    torch.save(payload, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> dict:
    """Load a sequence-only or late-fusion checkpoint.

    Returns:
        ``{"model": model, "ckpt": payload}`` with the model in eval mode.

    Example:
        loaded = load_checkpoint("runs/xxx/model.pt")
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("arch", "imunet") == "fusion":
        model = build_fusion_model(
            len(ckpt["config"]["gestures"]),
            in_ch=ckpt.get("in_ch", 6),
            n_global=int(ckpt["n_global"]),
        )
    else:
        model = build_model(len(ckpt["config"]["gestures"]), in_ch=ckpt.get("in_ch", 6))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return {"model": model, "ckpt": ckpt}
