"""Configurable GRU/TCN regressors for the nested neural search (V3).

The legacy fixed-configuration models in ``temporal_models.py`` are left
untouched so the archived pilot remains reproducible. These versions share the
same overall shape: a sequence branch plus a static branch, concatenated
before a small regression head. The sizes come from ``NeuralConfig``.

The TCN computes each dilated causal convolution as "stack the shifted inputs,
then one linear map". This is identical arithmetic to a left-padded
``Conv1d``, but PyTorch's CPU kernel for dilated ``Conv1d`` is about 50x
slower on these short (5-10 month) sequences.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .temporal_models import _RegressionHead, _StaticBranch


@dataclass(frozen=True)
class NeuralConfig:
    """One point of the neural search space (see ``temporal_search.sample_configs``)."""

    model: str  # "gru" or "tcn"
    hidden: int  # GRU hidden units, or TCN channels per block
    layers: int  # GRU layers, or TCN residual blocks (dilations 1, 2, 4, ...)
    kernel: int  # TCN kernel size; unused by GRU
    dropout: float
    static_hidden: int
    head_hidden: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    lr_decay: float  # learning rate multiplied by this every epoch; 1.0 = constant
    grad_clip: float  # 0 disables clipping
    static_missing_indicators: bool
    optimizer: str = "adam"  # "adam" (L2 penalty in the gradient) or "adamw" (decoupled decay)
    loss: str = "mse"  # "mse" or "huber" (delta = 1 on the standardized target)
    max_epochs: int = 300
    patience: int = 30

    def as_dict(self) -> dict:
        return asdict(self)


def tcn_receptive_field(kernel: int, layers: int) -> int:
    """Months seen by the last output: two convolutions per block, dilation 2**level."""
    return 1 + 2 * (kernel - 1) * (2**layers - 1)


class CausalConv(nn.Module):
    """Dilated causal convolution on ``(batch, channels, time)`` via shifted taps."""

    def __init__(self, n_in: int, n_out: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.kernel, self.dilation = kernel, dilation
        self.linear = nn.Linear(n_in * kernel, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps = x.shape[-1]
        padded = F.pad(x, ((self.kernel - 1) * self.dilation, 0))
        taps = [padded[:, :, j * self.dilation : j * self.dilation + steps] for j in range(self.kernel)]
        return self.linear(torch.cat(taps, dim=1).transpose(1, 2)).transpose(1, 2)


class _Block(nn.Module):
    def __init__(self, n_in: int, n_out: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = CausalConv(n_in, n_out, kernel, dilation)
        self.conv2 = CausalConv(n_out, n_out, kernel, dilation)
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(F.relu(self.conv1(x)))
        out = self.dropout(F.relu(self.conv2(out)))
        return F.relu(out + self.residual(x))


class TunedTCN(nn.Module):
    def __init__(self, n_channels: int, n_static: int, cfg: NeuralConfig) -> None:
        super().__init__()
        blocks, n_in = [], n_channels
        for level in range(cfg.layers):
            blocks.append(_Block(n_in, cfg.hidden, cfg.kernel, 2**level, cfg.dropout))
            n_in = cfg.hidden
        self.blocks = nn.Sequential(*blocks)
        self.static_branch = _StaticBranch(n_static, cfg.static_hidden, cfg.dropout)
        self.head = _RegressionHead(cfg.hidden + cfg.static_hidden, cfg.head_hidden, cfg.dropout)

    def forward(self, temporal: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        sequence = self.blocks(temporal.transpose(1, 2))[:, :, -1]
        return self.head(torch.cat([sequence, self.static_branch(static)], dim=-1))


class TunedGRU(nn.Module):
    def __init__(self, n_channels: int, n_static: int, cfg: NeuralConfig) -> None:
        super().__init__()
        self.gru = nn.GRU(
            n_channels,
            cfg.hidden,
            num_layers=cfg.layers,
            batch_first=True,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,
        )
        self.static_branch = _StaticBranch(n_static, cfg.static_hidden, cfg.dropout)
        self.head = _RegressionHead(cfg.hidden + cfg.static_hidden, cfg.head_hidden, cfg.dropout)

    def forward(self, temporal: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(temporal)
        return self.head(torch.cat([hidden[-1], self.static_branch(static)], dim=-1))


def build_tuned_model(cfg: NeuralConfig, n_channels: int, n_static: int, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    if cfg.model == "gru":
        return TunedGRU(n_channels, n_static, cfg)
    if cfg.model == "tcn":
        return TunedTCN(n_channels, n_static, cfg)
    raise ValueError(f"Unknown neural model {cfg.model!r}")
