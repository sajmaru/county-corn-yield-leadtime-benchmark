"""Reshape leadtime-gated tabular columns into temporal + static branches.

GRU/TCN encoders consume ordered (month, channel) sequences. The flat top-81
RF+SHAP selection used for Ridge/RF/HGB does not generalize to that shape, so
temporal models instead use the full leadtime-gated candidate pool: monthly
columns become sequence channels, everything else becomes static context. This
keeps the information universe and leakage-safe availability rules identical
to the tabular models while letting the temporal encoder do its own
representation learning, which is the actual question being tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import MONTHLY_PREFIXES, ForecastDate, leadtime_features


@dataclass(frozen=True)
class TemporalSplit:
    """Which candidate columns become sequence channels vs. static context."""

    temporal_prefixes: tuple[str, ...]
    static_features: tuple[str, ...]
    max_month: int

    @property
    def n_channels(self) -> int:
        return len(self.temporal_prefixes)

    @property
    def n_static(self) -> int:
        return len(self.static_features)


def build_temporal_split(
    data: pd.DataFrame, date: ForecastDate, with_nass: bool = True
) -> TemporalSplit:
    """Split one date's leadtime candidate pool into temporal/static parts.

    A prefix becomes a sequence channel only if every month 1..max_month is
    present as a column, so the resulting tensor is a clean rectangle. Any
    partial-coverage monthly columns fall back to static scalars rather than
    being silently dropped, so no leadtime-gated information is lost.
    """
    candidates = set(leadtime_features(data, date, with_nass=with_nass))
    max_month = date.max_month
    temporal_prefixes: list[str] = []
    static: list[str] = []
    consumed: set[str] = set()

    for prefix in MONTHLY_PREFIXES:
        if max_month == 0:
            break
        monthly_columns = [f"{prefix}_{month:02d}" for month in range(1, max_month + 1)]
        if all(column in candidates for column in monthly_columns):
            temporal_prefixes.append(prefix)
            consumed.update(monthly_columns)

    for column in candidates:
        if column not in consumed:
            static.append(column)

    return TemporalSplit(
        temporal_prefixes=tuple(temporal_prefixes),
        static_features=tuple(sorted(static)),
        max_month=max_month,
    )


def to_tensors(
    frame: pd.DataFrame,
    split: TemporalSplit,
    *,
    temporal_means: np.ndarray | None = None,
    static_means: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (temporal, static) float32 arrays with mean imputation.

    If ``temporal_means``/``static_means`` are omitted, they are computed from
    ``frame`` itself (intended for training folds only). Callers must reuse the
    training-fold means when transforming a test fold, matching
    ``cv.prepare_xy``'s train-only imputation discipline.
    """
    n_rows = len(frame)
    temporal = np.empty((n_rows, split.max_month, split.n_channels), dtype=np.float64)
    for channel, prefix in enumerate(split.temporal_prefixes):
        columns = [f"{prefix}_{month:02d}" for month in range(1, split.max_month + 1)]
        temporal[:, :, channel] = frame[columns].to_numpy(dtype=np.float64, copy=True)

    static = frame[list(split.static_features)].to_numpy(dtype=np.float64, copy=True)

    if temporal_means is None:
        temporal_means = np.nanmean(temporal.reshape(-1, split.n_channels), axis=0)
        temporal_means = np.where(np.isnan(temporal_means), 0.0, temporal_means)
    if static_means is None:
        static_means = np.nanmean(static, axis=0)
        static_means = np.where(np.isnan(static_means), 0.0, static_means)

    for channel in range(split.n_channels):
        nan_mask = np.isnan(temporal[:, :, channel])
        temporal[:, :, channel] = np.where(nan_mask, temporal_means[channel], temporal[:, :, channel])
    for column in range(static.shape[1]):
        nan_mask = np.isnan(static[:, column])
        static[nan_mask, column] = static_means[column]

    return (
        temporal.astype(np.float32),
        static.astype(np.float32),
        temporal_means,
        static_means,
    )
