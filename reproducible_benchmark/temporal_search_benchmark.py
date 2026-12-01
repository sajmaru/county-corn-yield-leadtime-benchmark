"""Outer-fold worker for the nested GRU/TCN search (importable by joblib workers)."""

from __future__ import annotations

import os
import pickle
import traceback
import warnings
from dataclasses import asdict

from .config import TARGET
from .cv import _prediction_metadata
from .features import FORECAST_DATES
from .nested_common import BASE_SEED, WF_MIN_TRAIN_YEARS, outer_folds, outer_split  # noqa: F401 (re-exported)
from .nested_common import benchmark_data as _data
from .nested_common import provenance as shared_provenance
from .temporal_data import build_temporal_split
from .temporal_search import SearchBudget, tune_and_predict
from .uncertainty import _derived_seed


def provenance() -> dict:
    return shared_provenance(("torch", "numpy", "pandas"))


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
