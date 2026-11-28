"""Protocol-aware inner validation splits for training-fold-only tuning.

Hyperparameters are chosen using only rows from the current outer training
fold. Each inner split mirrors the generalization question of its outer
protocol:

* ``loyo``: hold out groups of training years. Target-derived histories are
  rebuilt without the inner-validation years, just as outer LOYO folds exclude
  the held-out year.
* ``wf``: rolling origin. Each of the latest training years is validated with a
  model fitted only on earlier years. Histories are already past-only.
* ``loso``: hold out groups of training states. County histories use each
  county's own earlier yields, which are available at forecast time.

Group assignment is deterministic: sorted groups are dealt round-robin.
"""

from __future__ import annotations

import pandas as pd

from .config import TARGET
from .history import rebuild_history_features

INNER_GROUP_FOLDS = 5
WF_VALIDATION_YEARS = 3
PROTOCOLS = ("loyo", "wf", "loso")

InnerSplit = tuple[pd.DataFrame, pd.DataFrame]


def inner_splits(
    train: pd.DataFrame,
    protocol: str,
    target: str = TARGET,
) -> list[InnerSplit]:
    """Return ``(inner_train, inner_validation)`` frames for one outer fold."""
    if protocol == "loyo":
        return _year_group_splits(train, target)
    if protocol == "wf":
        return _rolling_origin_splits(train)
    if protocol == "loso":
        return _state_group_splits(train)
    raise ValueError(f"Unknown protocol {protocol!r}; expected one of {PROTOCOLS}")


def _round_robin(groups) -> list[list]:
    ordered = sorted(groups)
    n_folds = min(INNER_GROUP_FOLDS, len(ordered))
    if n_folds < 2:
        raise ValueError("Inner validation needs at least two groups in the training fold.")
    return [ordered[k::n_folds] for k in range(n_folds)]


def _year_group_splits(train: pd.DataFrame, target: str) -> list[InnerSplit]:
    splits: list[InnerSplit] = []
    for held_out in _round_robin(train["year"].unique()):
        held_out = {int(year) for year in held_out}
        rebuilt = rebuild_history_features(train, excluded_years=held_out, target=target)
        mask = rebuilt["year"].isin(held_out)
        splits.append((rebuilt[~mask], rebuilt[mask]))
    return splits


def _rolling_origin_splits(train: pd.DataFrame) -> list[InnerSplit]:
    years = sorted(int(year) for year in train["year"].unique())
    n_validation = min(WF_VALIDATION_YEARS, len(years) - 1)
    if n_validation < 1:
        raise ValueError("Rolling-origin validation needs at least two training years.")
    return [
        (train[train["year"] < year], train[train["year"] == year])
        for year in years[-n_validation:]
    ]


def _state_group_splits(train: pd.DataFrame) -> list[InnerSplit]:
    splits: list[InnerSplit] = []
    for held_out in _round_robin(train["state_fips"].unique()):
        mask = train["state_fips"].isin(held_out)
        splits.append((train[~mask], train[mask]))
    return splits
