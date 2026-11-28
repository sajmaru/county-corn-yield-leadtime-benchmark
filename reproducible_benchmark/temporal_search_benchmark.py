"""Outer-fold worker for the nested GRU/TCN search (importable by joblib workers)."""

from __future__ import annotations

import os
import pickle
import warnings
from dataclasses import asdict
from functools import lru_cache

import pandas as pd

from .config import TARGET
from .cv import _prediction_metadata
from .data import load_benchmark_matrix
from .features import FORECAST_DATES
from .history import prepare_loyo_fold, rebuild_history_features
from .temporal_data import build_temporal_split
from .temporal_search import SearchBudget, tune_and_predict
from .uncertainty import _derived_seed

WF_MIN_TRAIN_YEARS = 5  # matches the legacy temporal and tabular walk-forward folds
BASE_SEED = 42


@lru_cache(maxsize=1)
def _data() -> pd.DataFrame:
    return load_benchmark_matrix()


@lru_cache(maxsize=2)
def _history_data() -> pd.DataFrame:
    return rebuild_history_features(_data(), target=TARGET)


def outer_folds(protocol: str) -> list[int]:
    data = _data()
    if protocol == "loyo":
        return sorted(int(y) for y in data["year"].unique())
    if protocol == "wf":
        return sorted(int(y) for y in data["year"].unique())[WF_MIN_TRAIN_YEARS:]
    return sorted(int(s) for s in data["state_fips"].unique())


def outer_split(protocol: str, fold: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if protocol == "loyo":
        return prepare_loyo_fold(_data(), fold, target=TARGET)
    history = _history_data()
    if protocol == "wf":
        return history[history["year"] < fold], history[history["year"] == fold]
    return history[history["state_fips"] != fold], history[history["state_fips"] == fold]


def run_fold(task: tuple, budget: SearchBudget, path: str) -> str:
    model, date_label, protocol, fold = task
    os.environ["OMP_NUM_THREADS"] = "1"
    # All-missing static columns in early training years are imputed with 0 by design.
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    date = next(d for d in FORECAST_DATES if d.label == date_label)
    split = build_temporal_split(_data(), date, with_nass=True)
    train, test = outer_split(protocol, fold)
    result = tune_and_predict(train, test, split, model, protocol, budget,
                              seed=_derived_seed(BASE_SEED, task))
    n_inputs = split.n_channels * split.max_month + split.n_static
    result |= {
        "task": task,
        "budget": asdict(budget),
        "test": test[["FIPS", "year", "state_fips", TARGET]].reset_index(drop=True),
        "metadata": _prediction_metadata(train, test, n_candidates=n_inputs, n_selected=n_inputs, metadata={}),
        "n_temporal_channels": split.n_channels,
        "n_static_features": split.n_static,
    }
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(result, handle)
    os.replace(tmp, path)
    return path
