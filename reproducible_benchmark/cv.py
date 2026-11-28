"""Shared cross-validation utilities for the clean benchmark."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score

from .config import RANDOM_SEED, TARGET
from .feature_selection import (
    SelectionConfig,
    select_features_train_only,
    selection_method,
)
from .history import prepare_loyo_fold, rebuild_history_features
from .models import build_model
from .predictions import prediction_rows
from .preprocessing import prepare_xy
from .sparse_linear import SPARSE_MODELS, fit_predict_sparse

__all__ = ["prepare_xy", "metrics"]


def metrics(y_true, y_pred) -> dict[str, float]:
    """Compute pooled forecast metrics."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    r_value = pearsonr(y_true, y_pred)[0] if len(y_true) > 1 else np.nan
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "r": float(r_value),
        "mbe": float(np.mean(y_pred - y_true)),
        "rrmse": float(rmse / np.mean(y_true) * 100),
    }


def _prediction_metadata(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    n_candidates: int,
    n_selected: int,
    metadata: dict | None = None,
) -> dict[str, object]:
    """Return fold provenance attached to every OOF record."""
    years = train["year"]
    return {
        "experiment": "unspecified",
        **(metadata or {}),
        "n_train": len(train),
        "n_test": len(test),
        "train_year_min": int(years.min()),
        "train_year_max": int(years.max()),
        "n_candidates": n_candidates,
        "n_selected": n_selected,
        "random_seed": RANDOM_SEED,
        "history_semantics": "previous_observations_fold_safe_v1",
    }


def _fit_predict(train, test, features, target, model_name, protocol):
    """Fit one model on an outer fold; return truth, predictions, and tuning info.

    Fixed-configuration models return an empty tuning dict. Sparse linear
    models tune on protocol-aware inner splits of ``train`` only.
    """
    if model_name in SPARSE_MODELS:
        return fit_predict_sparse(train, test, features, target, model_name, protocol)
    x_train, y_train, x_test, y_test = prepare_xy(
        train, test, features, target=target, model_name=model_name
    )
    model = build_model(model_name)
    model.fit(x_train, y_train)
    return y_test, model.predict(x_test), {}


def leave_one_year_out(
    data: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    return_folds: bool = False,
) -> dict:
    """Leave one calendar year out and pool predictions across folds."""
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []

    for year in sorted(data["year"].unique()):
        train, test = prepare_loyo_fold(data, int(year), target=target)
        y_test, pred, tuning = _fit_predict(train, test, features, target, model_name, "loyo")
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {"fold": int(year), "n": len(y_test), "r2": r2_score(y_test, pred), **tuning}
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="loyo",
                fold=int(year),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(features),
                    n_selected=len(features),
                    metadata={"experiment": "fixed_feature_cv", **tuning},
                ),
            )
        )

    result = metrics(all_true, all_pred)
    result["predictions"] = predictions
    if return_folds:
        result["folds"] = fold_rows
    return result


def walk_forward(
    data: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    min_train_years: int = 5,
    return_folds: bool = False,
) -> dict:
    """Train on past years only and test the next year."""
    years = sorted(data["year"].unique())
    history_data = rebuild_history_features(data, target=target)
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []

    for i, year in enumerate(years):
        if i < min_train_years:
            continue
        train = history_data[history_data["year"] < year]
        test = history_data[history_data["year"] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        y_test, pred, tuning = _fit_predict(train, test, features, target, model_name, "wf")
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {"fold": int(year), "n": len(y_test), "r2": r2_score(y_test, pred), **tuning}
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="wf",
                fold=int(year),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(features),
                    n_selected=len(features),
                    metadata={"experiment": "fixed_feature_cv", **tuning},
                ),
            )
        )

    result = metrics(all_true, all_pred)
    result["predictions"] = predictions
    if return_folds:
        result["folds"] = fold_rows
    return result


def leave_one_state_out(
    data: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    return_folds: bool = False,
) -> dict:
    """Hold out each state FIPS code and pool predictions."""
    history_data = rebuild_history_features(data, target=target)
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []

    for state in sorted(history_data["state_fips"].unique()):
        train = history_data[history_data["state_fips"] != state]
        test = history_data[history_data["state_fips"] == state]
        y_test, pred, tuning = _fit_predict(train, test, features, target, model_name, "loso")
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {"fold": str(state), "n": len(y_test), "r2": r2_score(y_test, pred), **tuning}
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="loso",
                fold=str(state),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(features),
                    n_selected=len(features),
                    metadata={"experiment": "fixed_feature_cv", **tuning},
                ),
            )
        )

    result = metrics(all_true, all_pred)
    result["predictions"] = predictions
    if return_folds:
        result["folds"] = fold_rows
    return result


def evaluate_all_protocols(
    data: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    return_folds: bool = False,
) -> dict[str, dict]:
    """Run LOYO, Walk-Forward, and LOSO using one feature set."""
    return {
        "loyo": leave_one_year_out(data, features, target, model_name, return_folds),
        "wf": walk_forward(data, features, target, model_name, return_folds=return_folds),
        "loso": leave_one_state_out(data, features, target, model_name, return_folds),
    }


def _fit_predict_with_selected(
    train, test, candidates, target, model_name, selection_config, protocol
):
    def compute():
        selected, ranking = select_features_train_only(
            train,
            candidates,
            target=target,
            config=selection_config,
        )
        y_test, pred, tuning = _fit_predict(train, test, selected, target, model_name, protocol)
        return y_test, pred, selected, ranking, tuning

    result = _cached_fold(protocol, test, compute)
    if result is None:  # Another worker owns this fold; this pass is discarded.
        empty = pd.DataFrame(columns=["feature", "rank", "importance", "selected", "selection_method"])
        return test[target].to_numpy(dtype=float), np.zeros(len(test)), [], empty, {}
    return result


# Optional on-disk cache of finished outer folds, set by the sparse benchmark
# runner so interrupted cells resume per fold. With ``claim`` set, parallel
# workers split one cell's folds via lock files; unclaimed folds return None.
_FOLD_CACHE: dict = {"dir": None, "claim": False}


def set_fold_cache(directory, claim: bool = False) -> None:
    """Cache outer folds under ``directory`` (``None`` disables)."""
    _FOLD_CACHE.update(dir=directory, claim=claim)
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)


def _cached_fold(protocol, test, compute):
    directory = _FOLD_CACHE["dir"]
    if directory is None:
        return compute()
    fold = test["state_fips"].iloc[0] if protocol == "loso" else int(test["year"].iloc[0])
    path = directory / f"{protocol}__{fold}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    if _FOLD_CACHE["claim"]:
        try:
            os.close(os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return None
    result = compute()
    pd.to_pickle(result, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    return result


def _ranking_rows(ranking, metadata: dict) -> list[dict]:
    rows: list[dict] = []
    for _, row in ranking.iterrows():
        item = dict(metadata)
        item.update(
            {
                "feature": row["feature"],
                "rank": int(row["rank"]),
                "importance": row["importance"],
                "selected": bool(row["selected"]),
                "selection_method": row["selection_method"],
            }
        )
        rows.append(item)
    return rows


def leave_one_year_out_nested_selection(
    data: pd.DataFrame,
    candidates: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    selection_config: SelectionConfig | None = None,
    metadata: dict | None = None,
) -> dict:
    """LOYO with feature selection nested inside each held-out-year fold."""
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    selection_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "nested_cv",
        "selection_method": selection_method(selection_config or SelectionConfig()),
        **(metadata or {}),
    }

    for year in sorted(data["year"].unique()):
        train, test = prepare_loyo_fold(data, int(year), target=target)
        y_test, pred, selected, ranking, tuning = _fit_predict_with_selected(
            train, test, candidates, target, model_name, selection_config, "loyo"
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="loyo",
                fold=int(year),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(candidates),
                    n_selected=len(selected),
                    metadata={**base_meta, **tuning},
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {
                "fold": int(year),
                "n": len(y_test),
                "r2": r2_score(y_test, pred),
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                **tuning,
            }
        )
        selection_rows.extend(
            _ranking_rows(
                ranking,
                {
                    **base_meta,
                    "protocol": "loyo",
                    "fold": int(year),
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_candidates": len(candidates),
                    "n_selected": len(selected),
                },
            )
        )

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["selection_rows"] = selection_rows
    result["predictions"] = predictions
    return result


def walk_forward_nested_selection(
    data: pd.DataFrame,
    candidates: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    min_train_years: int = 5,
    selection_config: SelectionConfig | None = None,
    metadata: dict | None = None,
) -> dict:
    """Walk-forward CV with train-only nested feature selection."""
    years = sorted(data["year"].unique())
    history_data = rebuild_history_features(data, target=target)
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    selection_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "nested_cv",
        "selection_method": selection_method(selection_config or SelectionConfig()),
        **(metadata or {}),
    }

    for i, year in enumerate(years):
        if i < min_train_years:
            continue
        train = history_data[history_data["year"] < year]
        test = history_data[history_data["year"] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        y_test, pred, selected, ranking, tuning = _fit_predict_with_selected(
            train, test, candidates, target, model_name, selection_config, "wf"
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="wf",
                fold=int(year),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(candidates),
                    n_selected=len(selected),
                    metadata={**base_meta, **tuning},
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {
                "fold": int(year),
                "n": len(y_test),
                "r2": r2_score(y_test, pred),
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                **tuning,
            }
        )
        selection_rows.extend(
            _ranking_rows(
                ranking,
                {
                    **base_meta,
                    "protocol": "wf",
                    "fold": int(year),
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_candidates": len(candidates),
                    "n_selected": len(selected),
                },
            )
        )

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["selection_rows"] = selection_rows
    result["predictions"] = predictions
    return result


def leave_one_state_out_nested_selection(
    data: pd.DataFrame,
    candidates: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    selection_config: SelectionConfig | None = None,
    metadata: dict | None = None,
) -> dict:
    """LOSO with feature selection nested inside each held-out-state fold."""
    history_data = rebuild_history_features(data, target=target)
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    selection_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "nested_cv",
        "selection_method": selection_method(selection_config or SelectionConfig()),
        **(metadata or {}),
    }

    for state in sorted(history_data["state_fips"].unique()):
        train = history_data[history_data["state_fips"] != state]
        test = history_data[history_data["state_fips"] == state]
        y_test, pred, selected, ranking, tuning = _fit_predict_with_selected(
            train, test, candidates, target, model_name, selection_config, "loso"
        )
        predictions.extend(
            prediction_rows(
                test,
                pred,
                protocol="loso",
                fold=str(state),
                model=model_name,
                target=target,
                metadata=_prediction_metadata(
                    train,
                    test,
                    n_candidates=len(candidates),
                    n_selected=len(selected),
                    metadata={**base_meta, **tuning},
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append(
            {
                "fold": str(state),
                "n": len(y_test),
                "r2": r2_score(y_test, pred),
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                **tuning,
            }
        )
        selection_rows.extend(
            _ranking_rows(
                ranking,
                {
                    **base_meta,
                    "protocol": "loso",
                    "fold": str(state),
                    "n_train": len(train),
                    "n_test": len(test),
                    "n_candidates": len(candidates),
                    "n_selected": len(selected),
                },
            )
        )

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["selection_rows"] = selection_rows
    result["predictions"] = predictions
    return result


def evaluate_all_protocols_nested_selection(
    data: pd.DataFrame,
    candidates: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
    selection_config: SelectionConfig | None = None,
    metadata: dict | None = None,
) -> dict[str, dict]:
    """Run all protocols with train-only nested feature selection."""
    return {
        "loyo": leave_one_year_out_nested_selection(
            data, candidates, target, model_name, selection_config, metadata
        ),
        "wf": walk_forward_nested_selection(
            data,
            candidates,
            target,
            model_name,
            selection_config=selection_config,
            metadata=metadata,
        ),
        "loso": leave_one_state_out_nested_selection(
            data, candidates, target, model_name, selection_config, metadata
        ),
    }
