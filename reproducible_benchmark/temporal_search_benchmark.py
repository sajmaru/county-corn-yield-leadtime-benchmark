"""Outer-fold worker for the nested GRU/TCN search (importable by joblib workers)."""

from __future__ import annotations

import os
import pickle
import platform
import subprocess
import traceback
import warnings
from dataclasses import asdict
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from .config import TARGET
from .cv import _prediction_metadata
from .data import load_benchmark_matrix
from .features import FORECAST_DATES
from .history import prepare_loyo_fold, rebuild_history_features
from .provenance import file_sha256
from .temporal_data import build_temporal_split
from .temporal_search import SearchBudget, tune_and_predict
from .uncertainty import _derived_seed

WF_MIN_TRAIN_YEARS = 5  # matches the legacy temporal and tabular walk-forward folds
BASE_SEED = 42


@lru_cache(maxsize=1)
def _data() -> pd.DataFrame:
    return load_benchmark_matrix()


@lru_cache(maxsize=1)
def provenance() -> dict:
    """Data hash, code commit (and whether the tree was dirty), and key package versions."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()

    return {
        "data_sha256": file_sha256(),
        "code_commit": git("rev-parse", "HEAD"),
        "code_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                     "python": platform.python_version(), "platform": platform.platform()},
    }


@lru_cache(maxsize=2)
def _history_data() -> pd.DataFrame:
    return rebuild_history_features(_data(), target=TARGET)


def outer_folds(protocol: str) -> list:
    """Outer fold keys: years (int) for LOYO/WF, state codes (str, as stored) for LOSO."""
    data = _data()
    if protocol == "loyo":
        return sorted(int(y) for y in data["year"].unique())
    if protocol == "wf":
        return sorted(int(y) for y in data["year"].unique())[WF_MIN_TRAIN_YEARS:]
    return sorted(data["state_fips"].unique())


def outer_split(protocol: str, fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    if protocol == "loyo":
        train, test = prepare_loyo_fold(_data(), fold, target=TARGET)
    else:
        history = _history_data()
        column = "year" if protocol == "wf" else "state_fips"
        held_out = history[column] == fold
        train = history[history["year"] < fold] if protocol == "wf" else history[~held_out]
        test = history[held_out]
    if test.empty or train.empty:
        raise ValueError(f"Empty outer split for {protocol} fold {fold!r}")
    if not train[["FIPS", "year"]].merge(test[["FIPS", "year"]]).empty:
        raise ValueError(f"Outer train and test overlap for {protocol} fold {fold!r}")
    return train, test


def run_fold(task: tuple, budget: SearchBudget, path: str) -> str:
    """Run one fold; on failure write ``<path>.error`` so other folds keep running."""
    try:
        return _run_fold(task, budget, path)
    except Exception:  # noqa: BLE001 - recorded and reported by the runner
        with open(f"{path}.error", "w") as handle:
            handle.write(traceback.format_exc())
        return f"{path}.error"


def _run_fold(task: tuple, budget: SearchBudget, path: str) -> str:
    model, date_label, protocol, fold = task
    os.environ["OMP_NUM_THREADS"] = "1"
    # All-missing static columns in early training years are imputed with 0 by design.
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    date = next(d for d in FORECAST_DATES if d.label == date_label)
    split = build_temporal_split(_data(), date, with_nass=True)
    train, test = outer_split(protocol, fold)
    result = tune_and_predict(train, test, split, model, protocol, budget,
                              seed=_derived_seed(BASE_SEED, task),
                              config_seed=_derived_seed(BASE_SEED, (model, date_label)))
    n_inputs = split.n_channels * split.max_month + split.n_static
    result |= {
        "task": task,
        "budget": asdict(budget),
        "test": test[["FIPS", "year", "state_fips", TARGET]].reset_index(drop=True),
        "metadata": _prediction_metadata(train, test, n_candidates=n_inputs, n_selected=n_inputs, metadata={}),
        "n_temporal_channels": split.n_channels,
        "n_static_features": split.n_static,
        **provenance(),
    }
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(result, handle)
    os.replace(tmp, path)
    return path
