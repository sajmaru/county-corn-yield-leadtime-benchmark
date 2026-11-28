"""Inner-CV-tuned sparse linear regressors: L0 best subset and SCAD.

Both models follow the same contract inside one outer CV fold:

1. Prepare arrays using training-fold-only mean imputation and standardization.
   Each inner split repeats this on its own inner-training rows.
2. Compute validation predictions for every grid point on every inner split
   (``inner_cv.inner_splits``). Score each point by pooled validation MSE in
   bu/acre squared, and choose the minimum.
3. Refit the chosen configuration on the full outer-training fold and predict
   the outer test rows. The outer test fold is never used for tuning.

Search spaces:

* ``l0``: every support size from 1 to the number of non-constant predictors.
  Each size is solved by ``best_subset.best_subset_path``. This is pure L0, with
  no additional shrinkage.
* ``scad``: a gamma grid crossed with a log-spaced lambda path from the
  null-model penalty down to ``lambda_min_ratio`` times that value. The lambda
  path comes from the outer-training fold and is shared by every inner split.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .best_subset import best_subset_path
from .config import TARGET
from .inner_cv import inner_splits
from .preprocessing import prepare_xy
from .scad import lambda_grid, scad_path

SPARSE_MODELS = ("l0", "scad")
CONSTANT_TOL = 1e-12

# Optional per-process ledger: one JSON line per tuned outer fold. The
# benchmark runner sets it so long runs can be monitored and timed.
_progress_file: Path | None = None


def set_progress_file(path: Path | None) -> None:
    """Append one JSON line per tuned outer fold to ``path`` (``None`` disables)."""
    global _progress_file
    _progress_file = path


@dataclass(frozen=True)
class L0Config:
    """Best-subset search space; ``None`` means every available predictor."""

    max_support: int | None = None


@dataclass(frozen=True)
class ScadConfig:
    """SCAD search space and solver settings.

    Gamma spans from just above the admissible limit (2, for unit-variance
    inputs) to values where SCAD behaves like the lasso. A boundary choice
    therefore reflects the data, not a narrow grid.
    """

    gammas: tuple[float, ...] = (2.1, 2.5, 3.0, 3.7, 5.0, 10.0, 20.0, 50.0, 100.0)
    n_lambdas: int = 50
    lambda_min_ratio: float = 1e-4
    tol: float = 1e-8
    max_iter: int = 100
    max_epochs: int = 1000


@dataclass(frozen=True)
class _Arrays:
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_eval: np.ndarray
    y_eval: np.ndarray


@dataclass(frozen=True)
class _GridPredictions:
    predictions: np.ndarray
    n_nonzero: np.ndarray
    nonconverged: int


class _L0Search:
    method = "inner_cv_best_subset_swap_v1"

    def __init__(self, config: L0Config) -> None:
        self.config = config

    def grid(self, outer: _Arrays, splits: list[_Arrays]) -> list[dict]:
        available = min(arrays.x_fit.shape[1] for arrays in [outer, *splits])
        cap = self.config.max_support or available
        return [{"support_size": size} for size in range(1, min(cap, available) + 1)]

    def predict_grid(self, arrays: _Arrays, grid: list[dict]) -> _GridPredictions:
        x_fit, y_fit = arrays.x_fit, arrays.y_fit
        n_rows = len(y_fit)
        path = best_subset_path(
            x_fit.T @ x_fit / n_rows,
            x_fit.T @ (y_fit - y_fit.mean()) / n_rows,
            max_size=len(grid),
        )
        coefs = path.coefs[: len(grid)]
        return _GridPredictions(
            predictions=arrays.x_eval @ coefs.T + y_fit.mean(),
            n_nonzero=(coefs != 0).sum(axis=1),
            nonconverged=0,
        )

    @staticmethod
    def boundary(params: dict, grid: list[dict]) -> list[str]:
        return ["support_max"] if params["support_size"] == grid[-1]["support_size"] else []


class _ScadSearch:
    method = "inner_cv_scad_path_v1"

    def __init__(self, config: ScadConfig) -> None:
        self.config = config

    def grid(self, outer: _Arrays, splits: list[_Arrays]) -> list[dict]:
        cfg = self.config
        lambdas = lambda_grid(outer.x_fit, outer.y_fit, cfg.n_lambdas, cfg.lambda_min_ratio)
        return [
            {"gamma": float(gamma), "lambda": float(value), "lambda_index": index}
            for gamma in cfg.gammas
            for index, value in enumerate(lambdas)
        ]

    def predict_grid(self, arrays: _Arrays, grid: list[dict]) -> _GridPredictions:
        cfg = self.config
        predictions, n_nonzero, nonconverged = [], [], 0
        for gamma in dict.fromkeys(point["gamma"] for point in grid):
            lambdas = np.array([p["lambda"] for p in grid if p["gamma"] == gamma])
            path = scad_path(
                arrays.x_fit,
                arrays.y_fit,
                lambdas,
                gamma,
                cfg.tol,
                cfg.max_iter,
                cfg.max_epochs,
            )
            predictions.append(arrays.x_eval @ path.coefs.T + arrays.y_fit.mean())
            n_nonzero.append((path.coefs != 0).sum(axis=1))
            nonconverged += int((~path.converged).sum())
        return _GridPredictions(
            predictions=np.hstack(predictions),
            n_nonzero=np.concatenate(n_nonzero),
            nonconverged=nonconverged,
        )

    def boundary(self, params: dict, grid: list[dict]) -> list[str]:
        flags = []
        if params["lambda_index"] == self.config.n_lambdas - 1:
            flags.append("lambda_min")
        if params["gamma"] == min(self.config.gammas):
            flags.append("gamma_min")
        if params["gamma"] == max(self.config.gammas):
            flags.append("gamma_max")
        return flags


def build_search(model_name: str, config: L0Config | ScadConfig | None = None):
    """Return the tuning strategy for a sparse model name."""
    if model_name == "l0":
        return _L0Search(config or L0Config())
    if model_name == "scad":
        return _ScadSearch(config or ScadConfig())
    raise ValueError(f"Unknown sparse model {model_name!r}; expected one of {SPARSE_MODELS}")


def fit_predict_sparse(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "l0",
    protocol: str = "loyo",
    config: L0Config | ScadConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Tune on inner splits of ``train``, refit on ``train``, and predict ``test``."""
    started = time.time()
    search = build_search(model_name, config)
    outer = _prepare(train, test, features, target, model_name)
    splits = [
        _prepare(inner_train, inner_val, features, target, model_name)
        for inner_train, inner_val in inner_splits(train, protocol, target)
    ]
    grid = search.grid(outer, splits)

    squared_error = np.zeros(len(grid))
    n_validation = 0
    nonconverged = 0
    for arrays in splits:
        scored = search.predict_grid(arrays, grid)
        squared_error += ((scored.predictions - arrays.y_eval[:, None]) ** 2).sum(axis=0)
        n_validation += len(arrays.y_eval)
        nonconverged += scored.nonconverged
    inner_mse = squared_error / n_validation
    best = int(np.argmin(inner_mse))

    final = search.predict_grid(outer, grid)
    nonconverged += final.nonconverged
    params = grid[best]
    info: dict[str, object] = {
        "tuning_method": search.method,
        "tuning_params": json.dumps(params, sort_keys=True),
        "tuning_inner_rmse": float(np.sqrt(inner_mse[best])),
        "tuning_inner_splits": len(splits),
        "tuning_grid_size": len(grid),
        "tuning_boundary": ";".join(search.boundary(params, grid)) or "none",
        "tuning_n_nonzero": int(final.n_nonzero[best]),
        "tuning_nonconverged_fits": int(nonconverged),
    }
    _record_progress(model_name, protocol, test, time.time() - started)
    return outer.y_eval, final.predictions[:, best], info


def _record_progress(model_name: str, protocol: str, test: pd.DataFrame, seconds: float) -> None:
    if _progress_file is None:
        return
    fold = test["state_fips"].iloc[0] if protocol == "loso" else int(test["year"].iloc[0])
    entry = {"model": model_name, "protocol": protocol, "fold": str(fold), "seconds": seconds}
    with _progress_file.open("a") as stream:
        stream.write(json.dumps(entry) + "\n")


def _prepare(
    fit_rows: pd.DataFrame,
    eval_rows: pd.DataFrame,
    features: list[str],
    target: str,
    model_name: str,
) -> _Arrays:
    """Impute and standardize on ``fit_rows``; drop columns constant there."""
    x_fit, y_fit, x_eval, y_eval = prepare_xy(fit_rows, eval_rows, features, target, model_name)
    keep = x_fit.std(axis=0) > CONSTANT_TOL
    if not keep.any():
        raise ValueError("Every candidate predictor is constant on the fitting rows.")
    return _Arrays(x_fit[:, keep], y_fit, x_eval[:, keep], y_eval)
