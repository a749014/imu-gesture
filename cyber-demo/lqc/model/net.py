"""Two-layer TCN plus one-layer LSTM with an optional MLP branch for globals.

The sequence branch is the paper-style trunk: a pointwise stem, two residual
dilated temporal-convolution layers, then one LSTM that summarises what is
left.  Window-level (non-time-series) features take a separate MLP branch; the
two embeddings are concatenated before the classifier.  Groups that only use
one modality simply switch the other branch off.

Example:
    >>> model = GestureNet(n_seq=20, n_glob=139)
    >>> out = model(seq, valid, glob)          # doctest: +SKIP
    >>> out.shape
    torch.Size([2, 10])
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn


class TemporalBlock(nn.Module):
    """Residual dilated convolution block (one TCN layer).

    A ``1x1`` projection on the skip path keeps shapes compatible when the
    channel count or the temporal resolution changes.

    Attributes:
        conv: Dilated convolution over time.
        norm: Batch normalisation on the convolution output.
        drop: Dropout applied after the activation.
        skip: ``1x1`` projection used when the input shape differs.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 dilation: int, dropout: float, stride: int = 1) -> None:
        """Build one temporal block.

        Args:
            in_channels: Channels of the incoming feature map.
            out_channels: Channels produced by the dilated convolution.
            kernel_size: Temporal kernel width.
            dilation: Dilation factor of the convolution.
            dropout: Dropout probability after the activation.
            stride: Temporal stride, used by the first block to shorten the
                sequence before the LSTM.

        Example:
            >>> TemporalBlock(20, 64, 5, 1, 0.3).conv.kernel_size
            (5,)
        """
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              stride=stride, padding=padding, dilation=dilation)
        self.norm = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        needs_skip = stride != 1 or in_channels != out_channels
        self.skip: Optional[nn.Module] = (
            nn.Conv1d(in_channels, out_channels, 1, stride=stride)
            if needs_skip else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply convolution, normalisation, activation and the residual add.

        Args:
            x: ``(batch, in_channels, time)`` input feature map.

        Returns:
            ``(batch, out_channels, ceil(time / stride))`` output feature map.

        Example:
            >>> block = TemporalBlock(4, 8, 3, 1, 0.0)
            >>> block(torch.zeros(2, 4, 16)).shape
            torch.Size([2, 8, 16])
        """
        out = self.drop(self.act(self.norm(self.conv(x))))
        residual = x if self.skip is None else self.skip(x)
        return out + residual


class GestureNet(nn.Module):
    """Gesture classifier: TCN -> LSTM trunk plus an optional global MLP.

    Attributes:
        seq_stem: Pointwise convolution that lifts the raw channels.
        tcn1: First temporal block (dilation 1, stride 2).
        tcn2: Second temporal block (dilation 2).
        pool: Average pooling that shortens the sequence before the LSTM.
        lstm: Single-layer LSTM summarising the temporal features.
        glob_mlp: Two-layer MLP for window-level features.
        head: Final classifier over the concatenated embeddings.
    """

    def __init__(self, n_seq: int, n_glob: int, hidden: int = 128,
                 dropout: float = 0.3, lstm_pool: int = 4) -> None:
        """Assemble the two-branch network.

        Args:
            n_seq: Number of sequence channels (0 disables the sequence branch).
            n_glob: Number of window-level features (0 disables the MLP branch).
            hidden: Width of the TCN, the LSTM and both embeddings.
            dropout: Dropout probability used throughout.
            lstm_pool: Factor by which the TCN output is pooled before the LSTM.

        Raises:
            ValueError: If both branches are disabled.

        Example:
            >>> model = GestureNet(9, 0)
            >>> model.seq_stem.in_channels
            9
        """
        super().__init__()
        if n_seq == 0 and n_glob == 0:
            raise ValueError("at least one branch must be active")
        self.n_seq, self.n_glob = n_seq, n_glob
        self.lstm_pool = lstm_pool
        self.mask_pool = 2 * lstm_pool  # stride of the first block times the AvgPool

        if n_seq > 0:
            self.seq_stem = nn.Sequential(
                nn.Conv1d(n_seq, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64), nn.GELU())
            self.tcn1 = TemporalBlock(64, hidden, 5, dilation=1,
                                      dropout=dropout, stride=2)
            self.tcn2 = TemporalBlock(hidden, hidden, 5, dilation=2,
                                      dropout=dropout)
            self.pool = nn.AvgPool1d(lstm_pool)
            self.lstm = nn.LSTM(hidden, hidden, num_layers=1, batch_first=True)

        if n_glob > 0:
            self.glob_mlp = nn.Sequential(
                nn.Linear(n_glob, 256), nn.BatchNorm1d(256), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(256, hidden), nn.GELU())

        fused = hidden * (int(n_seq > 0) + int(n_glob > 0))
        self.head = nn.Sequential(
            nn.Linear(fused, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, 10))

    def forward(self, seq: torch.Tensor, valid: torch.Tensor,
                glob: torch.Tensor) -> torch.Tensor:
        """Run one batch through both branches and return class logits.

        Args:
            seq: ``(batch, n_seq, time)`` normalised waveforms.
            valid: ``(batch, time)`` bool mask, True on real (non-padded) steps.
            glob: ``(batch, n_glob)`` normalised window-level features.

        Returns:
            ``(batch, 10)`` logits.

        Example:
            >>> model = GestureNet(9, 0)
            >>> model(torch.zeros(2, 9, 400), torch.ones(2, 400, dtype=torch.bool),
            ...       torch.zeros(2, 0)).shape
            torch.Size([2, 10])
        """
        parts = []
        if self.n_seq > 0:
            x = self.tcn2(self.tcn1(self.seq_stem(seq)))
            x = self.pool(x)
            padded_steps = masked_pool_mask(valid, self.mask_pool)
            x = x.transpose(1, 2)
            out, _ = self.lstm(x)
            keep = (~padded_steps).float().unsqueeze(-1)
            steps = keep.sum(dim=1).clamp(min=1.0)
            parts.append((out * keep).sum(dim=1) / steps)
        if self.n_glob > 0:
            parts.append(self.glob_mlp(glob))
        return self.head(torch.cat(parts, dim=1))

    def count_parameters(self) -> int:
        """Return the number of trainable parameters.

        Args:
            None.

        Returns:
            Integer parameter count.

        Example:
            >>> GestureNet(9, 0).count_parameters() > 100_000
            True
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def masked_pool_mask(valid: torch.Tensor, factor: int) -> torch.Tensor:
    """Pool a validity mask with the same factor as the temporal features.

    Kept as a helper so the pooling behaviour can be tested in isolation.

    Args:
        valid: ``(batch, time)`` bool mask, True on real steps.
        factor: Pooling factor.

    Returns:
        ``(batch, ceil(time / factor))`` bool mask, True where the pooled step
        contains at least one padded sample.

    Example:
        >>> masked_pool_mask(torch.ones(1, 8, dtype=torch.bool), 4).tolist()
        [[False, False]]
    """
    padded = (~valid).float().unsqueeze(1)
    pooled = nn.functional.max_pool1d(padded, factor, factor)
    return pooled.squeeze(1) > 0.5
