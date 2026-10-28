"""GRU and TCN architectures for the temporal-model pilot.

Both models follow the same shape contract: a ``(batch, months, channels)``
sequence branch plus a ``(batch, n_static)`` static branch, concatenated before
a small regression head. Hyperparameters are fixed and untuned, matching how
Ridge/RF/HGB are configured in ``models.py`` -- no per-fold architecture search,
so the model comparison isn't confounded by unequal tuning effort.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TemporalModelConfig:
    """Fixed, untuned hyperparameters shared by GRU and TCN."""

    hidden_size: int = 64
    tcn_channels: tuple[int, ...] = (32, 32, 32)
    static_hidden: int = 32
    head_hidden: int = 32
    dropout: float = 0.1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 200
    patience: int = 15
    batch_size: int = 256
    seed: int = 42


class _StaticBranch(nn.Module):
    def __init__(self, n_static: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_static, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, static: torch.Tensor) -> torch.Tensor:
        return self.net(static)


class _RegressionHead(nn.Module):
    def __init__(self, n_in: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class GRURegressor(nn.Module):
    """Single-layer GRU encoder + static branch + regression head."""

    def __init__(self, n_channels: int, n_static: int, config: TemporalModelConfig) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=n_channels,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.static_branch = _StaticBranch(n_static, config.static_hidden, config.dropout)
        self.head = _RegressionHead(
            config.hidden_size + config.static_hidden, config.head_hidden, config.dropout
        )

    def forward(self, temporal: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(temporal)
        sequence_embedding = hidden[-1]
        static_embedding = self.static_branch(static)
        return self.head(torch.cat([sequence_embedding, static_embedding], dim=-1))


class _TemporalBlock(nn.Module):
    """One dilated causal convolution block with a residual connection."""

    def __init__(self, n_in: int, n_out: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(n_in, n_out, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(n_out, n_out, kernel_size, padding=padding, dilation=dilation)
        self.padding = padding
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None

    def _causal_trim(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.padding] if self.padding > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dropout(self.relu(self._causal_trim(self.conv1(x))))
        out = self.dropout(self.relu(self._causal_trim(self.conv2(out))))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class TCNRegressor(nn.Module):
    """Dilated causal convolution stack + static branch + regression head."""

    def __init__(self, n_channels: int, n_static: int, config: TemporalModelConfig) -> None:
        super().__init__()
        blocks = []
        in_channels = n_channels
        for level, out_channels in enumerate(config.tcn_channels):
            blocks.append(
                _TemporalBlock(
                    in_channels, out_channels, kernel_size=3, dilation=2**level, dropout=config.dropout
                )
            )
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.static_branch = _StaticBranch(n_static, config.static_hidden, config.dropout)
        self.head = _RegressionHead(
            config.tcn_channels[-1] + config.static_hidden, config.head_hidden, config.dropout
        )

    def forward(self, temporal: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        # Conv1d expects (batch, channels, months); inputs arrive (batch, months, channels).
        encoded = self.blocks(temporal.transpose(1, 2))
        sequence_embedding = encoded[:, :, -1]
        static_embedding = self.static_branch(static)
        return self.head(torch.cat([sequence_embedding, static_embedding], dim=-1))


def build_temporal_model(
    model_name: str, n_channels: int, n_static: int, config: TemporalModelConfig
) -> nn.Module:
    """Return an unfitted temporal model by short name."""
    torch.manual_seed(config.seed)
    if model_name == "gru":
        return GRURegressor(n_channels, n_static, config)
    if model_name == "tcn":
        return TCNRegressor(n_channels, n_static, config)
    raise ValueError(f"Unknown temporal model_name: {model_name}")
