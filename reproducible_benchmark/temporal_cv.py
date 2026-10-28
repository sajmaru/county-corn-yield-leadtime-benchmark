"""LOYO/WF/LOSO evaluation loops for the GRU/TCN temporal pilot.

Mirrors ``cv.py``'s fold structure and OOF output exactly (same years/states,
same leakage-safe history rebuild, same ``metrics()``, same
``prediction_rows``/``validate_oof_frame`` schema) across all three protocols,
so GRU/TCN results are directly comparable to Ridge/RF/HGB at every
granularity. The only intentional difference is the absence of flat top-k
feature selection, documented in ``temporal_data.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import TARGET
from .cv import _prediction_metadata, metrics
from .features import ForecastDate
from .history import prepare_loyo_fold, rebuild_history_features
from .predictions import prediction_rows
from .temporal_data import TemporalSplit, build_temporal_split, to_tensors
from .temporal_models import TemporalModelConfig, build_temporal_model

VALIDATION_YEARS = 2
MIN_FIT_YEARS = 2


def _progress(iterable, desc: str):
    """Wrap an iterable with a tqdm progress bar if tqdm is installed."""
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    return tqdm(iterable, desc=desc, unit="fold")


def _select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _standardize(train: np.ndarray, *axes: int) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=axes, keepdims=True)
    std = train.std(axis=axes, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _split_fit_validation(train: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean row masks for (fit, validation) within one training fold."""
    years = sorted(train["year"].unique())
    n_val = VALIDATION_YEARS if len(years) - VALIDATION_YEARS >= MIN_FIT_YEARS else max(
        0, len(years) - MIN_FIT_YEARS
    )
    val_years = set(years[len(years) - n_val :]) if n_val > 0 else set()
    val_mask = train["year"].isin(val_years).to_numpy()
    return ~val_mask, val_mask


def fit_predict_temporal(
    train: pd.DataFrame,
    test: pd.DataFrame,
    split: TemporalSplit,
    model_name: str,
    config: TemporalModelConfig | None = None,
    target: str = TARGET,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one temporal model on a WF training fold and predict the test fold."""
    config = config or TemporalModelConfig()
    device = _select_device()
    torch.manual_seed(config.seed)

    temporal_train, static_train, temporal_means, static_means = to_tensors(train, split)
    temporal_test, static_test, _, _ = to_tensors(
        test, split, temporal_means=temporal_means, static_means=static_means
    )

    t_mean, t_std = _standardize(temporal_train, 0, 1)
    s_mean, s_std = _standardize(static_train, 0)
    temporal_train = (temporal_train - t_mean) / t_std
    temporal_test = (temporal_test - t_mean) / t_std
    static_train = (static_train - s_mean) / s_std
    static_test = (static_test - s_mean) / s_std

    y_train = train[target].to_numpy(dtype=np.float32)
    y_test = test[target].to_numpy(dtype=np.float32)
    fit_mask, val_mask = _split_fit_validation(train)

    def to_device(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=device)

    temporal_fit, static_fit, y_fit = (
        to_device(temporal_train[fit_mask]),
        to_device(static_train[fit_mask]),
        to_device(y_train[fit_mask]),
    )
    has_validation = val_mask.any()
    if has_validation:
        temporal_val, static_val, y_val = (
            to_device(temporal_train[val_mask]),
            to_device(static_train[val_mask]),
            to_device(y_train[val_mask]),
        )

    model = build_temporal_model(model_name, split.n_channels, split.n_static, config).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(config.seed)

    best_state = {key: value.clone() for key, value in model.state_dict().items()}
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    n_fit = temporal_fit.shape[0]

    for _epoch in range(config.max_epochs):
        model.train()
        permutation = torch.randperm(n_fit, generator=generator)
        for start in range(0, n_fit, config.batch_size):
            batch_idx = permutation[start : start + config.batch_size]
            optimizer.zero_grad()
            prediction = model(temporal_fit[batch_idx], static_fit[batch_idx])
            loss = loss_fn(prediction, y_fit[batch_idx])
            loss.backward()
            optimizer.step()

        if not has_validation:
            continue
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(temporal_val, static_val), y_val).item()
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        prediction = model(to_device(temporal_test), to_device(static_test))
    return y_test.astype(float), prediction.cpu().numpy().astype(float)


def walk_forward_temporal(
    data: pd.DataFrame,
    date: ForecastDate,
    model_name: str,
    with_nass: bool = True,
    min_train_years: int = 5,
    config: TemporalModelConfig | None = None,
    target: str = TARGET,
    metadata: dict | None = None,
) -> dict:
    """Walk-forward evaluation of one temporal model at one forecast date."""
    split = build_temporal_split(data, date, with_nass=with_nass)
    if split.n_channels == 0:
        raise ValueError(f"No clean monthly channels available for {date.label}")

    history_data = rebuild_history_features(data, target=target)
    years = sorted(history_data["year"].unique())
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "temporal_pilot",
        "selection_method": "full_candidate_pool_temporal_split_v1",
        "n_temporal_channels": split.n_channels,
        "n_static_features": split.n_static,
        **(metadata or {}),
    }

    for index, year in _progress(list(enumerate(years)), f"wf {model_name} {date.label}"):
        if index < min_train_years:
            continue
        train = history_data[history_data["year"] < year]
        test = history_data[history_data["year"] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        y_test, pred = fit_predict_temporal(train, test, split, model_name, config, target)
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
                    n_candidates=split.n_channels * split.max_month + split.n_static,
                    n_selected=split.n_channels * split.max_month + split.n_static,
                    metadata=base_meta,
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append({"fold": int(year), "n": len(y_test), "r2": metrics(y_test, pred)["r2"]})

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["predictions"] = predictions
    return result


def leave_one_year_out_temporal(
    data: pd.DataFrame,
    date: ForecastDate,
    model_name: str,
    with_nass: bool = True,
    config: TemporalModelConfig | None = None,
    target: str = TARGET,
    metadata: dict | None = None,
) -> dict:
    """LOYO evaluation of one temporal model at one forecast date.

    Uses ``prepare_loyo_fold`` so the held-out year is masked from every later
    training row's history, matching ``cv.leave_one_year_out_nested_selection``.
    """
    split = build_temporal_split(data, date, with_nass=with_nass)
    if split.n_channels == 0:
        raise ValueError(f"No clean monthly channels available for {date.label}")

    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "temporal_pilot",
        "selection_method": "full_candidate_pool_temporal_split_v1",
        "n_temporal_channels": split.n_channels,
        "n_static_features": split.n_static,
        **(metadata or {}),
    }

    for year in _progress(sorted(data["year"].unique()), f"loyo {model_name} {date.label}"):
        train, test = prepare_loyo_fold(data, int(year), target=target)
        y_test, pred = fit_predict_temporal(train, test, split, model_name, config, target)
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
                    n_candidates=split.n_channels * split.max_month + split.n_static,
                    n_selected=split.n_channels * split.max_month + split.n_static,
                    metadata=base_meta,
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append({"fold": int(year), "n": len(y_test), "r2": metrics(y_test, pred)["r2"]})

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["predictions"] = predictions
    return result


def leave_one_state_out_temporal(
    data: pd.DataFrame,
    date: ForecastDate,
    model_name: str,
    with_nass: bool = True,
    config: TemporalModelConfig | None = None,
    target: str = TARGET,
    metadata: dict | None = None,
) -> dict:
    """LOSO evaluation of one temporal model at one forecast date."""
    split = build_temporal_split(data, date, with_nass=with_nass)
    if split.n_channels == 0:
        raise ValueError(f"No clean monthly channels available for {date.label}")

    history_data = rebuild_history_features(data, target=target)
    all_true: list[float] = []
    all_pred: list[float] = []
    fold_rows: list[dict] = []
    predictions: list[dict] = []
    base_meta = {
        "experiment": "temporal_pilot",
        "selection_method": "full_candidate_pool_temporal_split_v1",
        "n_temporal_channels": split.n_channels,
        "n_static_features": split.n_static,
        **(metadata or {}),
    }

    for state in _progress(sorted(history_data["state_fips"].unique()), f"loso {model_name} {date.label}"):
        train = history_data[history_data["state_fips"] != state]
        test = history_data[history_data["state_fips"] == state]
        y_test, pred = fit_predict_temporal(train, test, split, model_name, config, target)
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
                    n_candidates=split.n_channels * split.max_month + split.n_static,
                    n_selected=split.n_channels * split.max_month + split.n_static,
                    metadata=base_meta,
                ),
            )
        )
        all_true.extend(y_test)
        all_pred.extend(pred)
        fold_rows.append({"fold": str(state), "n": len(y_test), "r2": metrics(y_test, pred)["r2"]})

    result = metrics(all_true, all_pred)
    result["folds"] = fold_rows
    result["predictions"] = predictions
    return result


def evaluate_all_protocols_temporal(
    data: pd.DataFrame,
    date: ForecastDate,
    model_name: str,
    with_nass: bool = True,
    config: TemporalModelConfig | None = None,
    target: str = TARGET,
    metadata: dict | None = None,
) -> dict[str, dict]:
    """Run LOYO, Walk-Forward, and LOSO for one temporal model at one date."""
    return {
        "loyo": leave_one_year_out_temporal(data, date, model_name, with_nass, config, target, metadata),
        "wf": walk_forward_temporal(data, date, model_name, with_nass, config=config, target=target, metadata=metadata),
        "loso": leave_one_state_out_temporal(data, date, model_name, with_nass, config, target, metadata),
    }
