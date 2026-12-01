"""Pieces shared by the nested neural and tabular searches.

Outer folds match the legacy benchmark exactly: LOYO with fold-safe rebuilt
histories, walk-forward from the sixth year, and LOSO by state.
"""

from __future__ import annotations

import os
import platform
import subprocess
from functools import lru_cache
from importlib.metadata import version

import numpy as np
import pandas as pd

from .config import TARGET
from .data import load_benchmark_matrix
from .history import prepare_loyo_fold, rebuild_history_features
from .provenance import file_sha256

WF_MIN_TRAIN_YEARS = 5  # matches the legacy temporal and tabular walk-forward folds
BASE_SEED = 42
PROTOCOLS = ("loyo", "wf", "loso")


@lru_cache(maxsize=1)
def benchmark_data() -> pd.DataFrame:
    return load_benchmark_matrix()


@lru_cache(maxsize=1)
def _history_data() -> pd.DataFrame:
    return rebuild_history_features(benchmark_data(), target=TARGET)


@lru_cache(maxsize=4)
def provenance(packages: tuple[str, ...] = ("numpy", "pandas", "scikit-learn")) -> dict:
    """Data hash, code commit (and whether the tree was dirty), and package versions."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True).stdout.strip()

    return {
        "data_sha256": file_sha256(),
        "code_commit": git("rev-parse", "HEAD"),
        "code_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "versions": {**{name: version(name) for name in packages},
                     "python": platform.python_version(), "platform": platform.platform()},
    }


def outer_folds(protocol: str) -> list:
    """Outer fold keys: years (int) for LOYO/WF, state codes (str, as stored) for LOSO."""
    data = benchmark_data()
    if protocol == "loyo":
        return sorted(int(y) for y in data["year"].unique())
    if protocol == "wf":
        return sorted(int(y) for y in data["year"].unique())[WF_MIN_TRAIN_YEARS:]
    return sorted(data["state_fips"].unique())


def outer_split(protocol: str, fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    if protocol == "loyo":
        train, test = prepare_loyo_fold(benchmark_data(), fold, target=TARGET)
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


def pooled_curve(curves: list[list[float]], weights: list[int]) -> np.ndarray:
    """Row-weighted mean validation MSE per step; short curves keep their last value."""
    length = max(len(c) for c in curves)
    padded = np.array([list(c) + [c[-1]] * (length - len(c)) for c in curves])
    return (padded * np.array(weights)[:, None]).sum(axis=0) / sum(weights)
