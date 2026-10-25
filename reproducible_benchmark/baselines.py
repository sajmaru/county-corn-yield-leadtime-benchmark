"""Leak-safe historical-yield baselines for walk-forward evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PAST_TREND, TARGET
from .cv import metrics
from .history import rebuild_history_features
from .predictions import prediction_rows, validate_oof_frame

BASELINE_COLUMNS = {
    "baseline_previous_observation": "baseline_previous",
    "baseline_mean5_observations": "baseline_mean5",
    "baseline_past_trend": PAST_TREND,
}


def historical_wf_baselines(
    data: pd.DataFrame,
    target: str = TARGET,
    min_train_years: int = 5,
    data_sha256: str = "unspecified",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate three historical baselines on one identical WF sample.

    The common sample requires five earlier observations from the same reporting
    unit. "Five-year mean" therefore means the previous five observed yields,
    matching the benchmark's gap-tolerant history semantics.
    """
    history = _add_baseline_values(data, target)
    years = sorted(history["year"].unique())
    test_years = years[min_train_years:]
    eligible = history[
        history["year"].isin(test_years)
        & history[list(BASELINE_COLUMNS.values())].notna().all(axis=1)
    ].copy()

    oof_rows: list[dict] = []
    for year in test_years:
        test = eligible[eligible["year"] == year]
        if test.empty:
            continue
        train = history[history["year"] < year]
        metadata = {
            "experiment": "historical_wf_baselines",
            "variant": "history_only",
            "comparison_sample": "common_five_observation_history",
            "data_sha256": data_sha256,
            "n_train": len(train),
            "n_test": len(test),
            "train_year_min": int(train["year"].min()),
            "train_year_max": int(train["year"].max()),
            "n_candidates": 1,
            "n_selected": 1,
        }
        for model, column in BASELINE_COLUMNS.items():
            oof_rows.extend(
                prediction_rows(
                    test,
                    test[column].to_numpy(dtype=float),
                    protocol="wf",
                    fold=int(year),
                    model=model,
                    target=target,
                    metadata=metadata,
                )
            )

    oof = pd.DataFrame(oof_rows)
    validate_oof_frame(oof)
    summary_rows = []
    for model, group in oof.groupby("model", sort=False):
        row = {
            "model": model,
            "protocol": "wf",
            "comparison_sample": "common_five_observation_history",
            "n": len(group),
            "first_test_year": int(group["year"].min()),
            "last_test_year": int(group["year"].max()),
        }
        row.update(metrics(group["observed"], group["predicted"]))
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), oof


def compare_models_on_baseline_sample(
    model_oof: pd.DataFrame,
    baseline_oof: pd.DataFrame,
) -> pd.DataFrame:
    """Score WF model predictions on the exact historical-baseline rows."""
    for label, frame in (("model", model_oof), ("baseline", baseline_oof)):
        if "data_sha256" not in frame:
            raise ValueError(f"{label} OOF records lack a data_sha256 provenance field")
        hashes = frame["data_sha256"].dropna().unique()
        if len(hashes) != 1:
            raise ValueError(f"{label} OOF records do not have one data SHA-256")
    if model_oof["data_sha256"].iloc[0] != baseline_oof["data_sha256"].iloc[0]:
        raise ValueError("Model and baseline OOF records use different input matrices")

    reference = (
        baseline_oof[baseline_oof["model"] == "baseline_mean5_observations"]
        [["FIPS", "year", "observed"]]
        .drop_duplicates(["FIPS", "year"])
    )
    model_wf = model_oof[model_oof["protocol"] == "wf"].copy()
    group_columns = [
        column for column in ("experiment", "date_label", "variant", "model")
        if column in model_wf.columns
    ]
    rows = []
    for keys, group in model_wf.groupby(group_columns, dropna=False, sort=False):
        aligned = reference.merge(
            group[["FIPS", "year", "observed", "predicted"]],
            on=["FIPS", "year"],
            how="left",
            suffixes=("_baseline", "_model"),
            validate="one_to_one",
        )
        if aligned["predicted"].isna().any():
            raise ValueError("Model OOF predictions do not cover the baseline comparison sample")
        if not np.allclose(aligned["observed_baseline"], aligned["observed_model"]):
            raise ValueError("Observed targets differ between model and baseline OOF records")
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_columns, key_values))
        row.update(
            {
                "protocol": "wf",
                "comparison_sample": "common_five_observation_history",
                "n": len(aligned),
                **metrics(aligned["observed_baseline"], aligned["predicted"]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _add_baseline_values(data: pd.DataFrame, target: str) -> pd.DataFrame:
    """Add past-only persistence and strict five-observation means."""
    history = rebuild_history_features(data, target=target).sort_values(
        ["FIPS", "year"]
    )
    grouped = history.groupby("FIPS", sort=False)[target]
    history["baseline_previous"] = grouped.shift(1)
    history["baseline_mean5"] = grouped.transform(
        lambda values: values.shift(1).rolling(5, min_periods=5).mean()
    )
    for column in BASELINE_COLUMNS.values():
        history[column] = pd.to_numeric(history[column], errors="coerce")
        history.loc[~np.isfinite(history[column]), column] = np.nan
    return history
