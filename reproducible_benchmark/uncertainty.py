"""Year-cluster uncertainty for walk-forward OOF predictions."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

CORE_METRICS = ("r2", "rmse", "mae")


def cluster_bootstrap_intervals(
    oof: pd.DataFrame,
    *,
    group_columns: Sequence[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Return pooled metric intervals by resampling test years as clusters."""
    _validate_bootstrap_input(oof, group_columns, n_boot)
    rows: list[dict[str, object]] = []
    for keys, group in oof.groupby(list(group_columns), dropna=False, sort=False):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        metadata = dict(zip(group_columns, key_values))
        effective_seed = _derived_seed(seed, key_values)
        estimates, draws, n_clusters = _bootstrap_metric_draws(
            group, n_boot=n_boot, seed=effective_seed
        )
        for metric in CORE_METRICS:
            values = draws[metric]
            rows.append(
                {
                    **metadata,
                    "metric": metric,
                    "estimate": estimates[metric],
                    "ci_low": float(np.quantile(values, 0.025)),
                    "ci_high": float(np.quantile(values, 0.975)),
                    "n": len(group),
                    "n_year_clusters": n_clusters,
                    "n_boot": n_boot,
                    "seed": seed,
                    "effective_seed": effective_seed,
                    "cluster": "test_year",
                }
            )
    return pd.DataFrame(rows)


def adjacent_date_effects(
    oof: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimate paired adjacent-date metric changes on matching WF rows."""
    required = {
        "FIPS",
        "year",
        "observed",
        "predicted",
        "protocol",
        "model",
        "date_label",
        "date_order",
        "variant",
        "experiment",
        "data_sha256",
    }
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"Adjacent-date OOF is missing columns: {sorted(missing)}")
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")

    wf = oof[oof["protocol"] == "wf"].copy()
    grouping = ["experiment", "model", "variant", "data_sha256"]
    rows: list[dict[str, object]] = []
    for keys, group in wf.groupby(grouping, dropna=False, sort=False):
        orders = sorted(group["date_order"].unique())
        if any(late != early + 1 for early, late in zip(orders, orders[1:])):
            raise ValueError("Lead-time OOF has nonconsecutive date orders")
        for early_order, late_order in zip(orders, orders[1:]):
            early = group[group["date_order"] == early_order]
            late = group[group["date_order"] == late_order]
            early_keys = set(zip(early["FIPS"], early["year"]))
            late_keys = set(zip(late["FIPS"], late["year"]))
            if early_keys != late_keys:
                raise ValueError("Adjacent dates do not contain identical OOF rows")
            paired = early[["FIPS", "year", "observed", "predicted", "date_label"]].merge(
                late[["FIPS", "year", "observed", "predicted", "date_label"]],
                on=["FIPS", "year"],
                how="inner",
                suffixes=("_early", "_late"),
                validate="one_to_one",
            )
            if paired.empty:
                raise ValueError("Adjacent dates have no matching OOF rows")
            if not np.allclose(paired["observed_early"], paired["observed_late"]):
                raise ValueError("Adjacent dates have different observed targets")
            early_label = str(paired["date_label_early"].iloc[0])
            late_label = str(paired["date_label_late"].iloc[0])
            metadata_keys = keys if isinstance(keys, tuple) else (keys,)
            effective_seed = _derived_seed(
                seed, (*metadata_keys, int(early_order), int(late_order))
            )
            estimates, draws, n_clusters = _paired_date_draws(
                paired, n_boot=n_boot, seed=effective_seed
            )
            metadata = dict(zip(grouping, metadata_keys))
            for metric in CORE_METRICS:
                delta_draws = draws[metric]
                delta = estimates[metric]
                delta_low = float(np.quantile(delta_draws, 0.025))
                delta_high = float(np.quantile(delta_draws, 0.975))
                improvement_low = delta_low if metric == "r2" else -delta_high
                improvement_high = delta_high if metric == "r2" else -delta_low
                rows.append(
                    {
                        **metadata,
                        "early_date": early_label,
                        "late_date": late_label,
                        "early_order": int(early_order),
                        "late_order": int(late_order),
                        "metric": metric,
                        "delta_late_minus_early": delta,
                        "delta_ci_low": delta_low,
                        "delta_ci_high": delta_high,
                        "improvement": delta if metric == "r2" else -delta,
                        "improvement_ci_low": improvement_low,
                        "improvement_ci_high": improvement_high,
                        "claim_scope": (
                            "main_comparison_july_to_august"
                            if (early_label, late_label) == ("Jul 1", "Aug 1")
                            else "exploratory"
                        ),
                        "n_matched": len(paired),
                        "n_year_clusters": n_clusters,
                        "n_boot": n_boot,
                        "seed": seed,
                        "effective_seed": effective_seed,
                    }
                )
    return pd.DataFrame(rows)


def paired_model_difference(
    reference: pd.DataFrame,
    challenger: pd.DataFrame,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Pooled challenger-minus-reference metrics with year-cluster 95% intervals.

    Both frames must hold identical (FIPS, year) rows with identical targets.
    Reuses the adjacent-date paired bootstrap: "early" is the reference and
    "late" the challenger, so positive R2 / negative RMSE favor the challenger.
    """
    return seed_mean_paired_difference([reference], [challenger], n_boot=n_boot, seed=seed)


def seed_mean_paired_difference(
    references: Sequence[pd.DataFrame],
    challengers: Sequence[pd.DataFrame],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Seed-averaged pooled challenger-minus-reference metrics with year-cluster intervals.

    Each list holds one OOF frame per training seed. Runs are paired by index,
    cycling the shorter list (a deterministic model has one run). Every pair
    uses the same year resamples, so bootstrap draws are averaged elementwise.
    """
    n_pairs = max(len(references), len(challengers))
    results = [
        _paired_date_draws(_paired_rows(references[i % len(references)], challengers[i % len(challengers)]),
                           n_boot=n_boot, seed=seed)
        for i in range(n_pairs)
    ]
    row: dict[str, float] = {"n_matched": len(references[0]), "n_year_clusters": results[0][2],
                             "n_seed_pairs": n_pairs}
    for metric in CORE_METRICS:
        draws = np.mean([draw[metric] for _, draw, _ in results], axis=0)
        row[f"pooled_delta_{metric}"] = float(np.mean([estimate[metric] for estimate, _, _ in results]))
        row[f"pooled_delta_{metric}_ci_low"] = float(np.quantile(draws, 0.025))
        row[f"pooled_delta_{metric}_ci_high"] = float(np.quantile(draws, 0.975))
    return row


def _paired_rows(reference: pd.DataFrame, challenger: pd.DataFrame) -> pd.DataFrame:
    columns = ["FIPS", "year", "observed", "predicted"]
    paired = reference[columns].merge(
        challenger[columns],
        on=["FIPS", "year"],
        how="inner",
        suffixes=("_early", "_late"),
        validate="one_to_one",
    )
    if not len(paired) == len(reference) == len(challenger):
        raise ValueError("Reference and challenger do not contain identical OOF rows")
    if not np.allclose(paired["observed_early"], paired["observed_late"]):
        raise ValueError("Reference and challenger have different observed targets")
    return paired


def _bootstrap_metric_draws(
    data: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    clusters = _year_clusters(data)
    estimates = _core_metrics(data["observed"], data["predicted"])
    rng = np.random.default_rng(seed)
    draws = {metric: np.empty(n_boot, dtype=float) for metric in CORE_METRICS}
    for index in range(n_boot):
        sample = rng.integers(0, len(clusters), size=len(clusters))
        observed = np.concatenate([clusters[item][0] for item in sample])
        predicted = np.concatenate([clusters[item][1] for item in sample])
        values = _core_metrics(observed, predicted)
        for metric in CORE_METRICS:
            draws[metric][index] = values[metric]
    return estimates, draws, len(clusters)


def _paired_date_draws(
    paired: pd.DataFrame,
    *,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    columns = ["observed_early", "predicted_early", "observed_late", "predicted_late"]
    clusters = [group[columns].to_numpy(dtype=float) for _, group in paired.groupby("year", sort=True)]
    estimates = _metric_differences(paired[columns].to_numpy(dtype=float))
    rng = np.random.default_rng(seed)
    draws = {metric: np.empty(n_boot, dtype=float) for metric in CORE_METRICS}
    for index in range(n_boot):
        sample = rng.integers(0, len(clusters), size=len(clusters))
        values = _metric_differences(np.concatenate([clusters[item] for item in sample]))
        for metric in CORE_METRICS:
            draws[metric][index] = values[metric]
    return estimates, draws, len(clusters)


def _metric_differences(paired: np.ndarray) -> dict[str, float]:
    """Columns: observed/predicted for the reference (early), then the challenger (late)."""
    early = _core_metrics(paired[:, 0], paired[:, 1])
    late = _core_metrics(paired[:, 2], paired[:, 3])
    return {metric: late[metric] - early[metric] for metric in CORE_METRICS}


def _year_clusters(data: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    clusters = [
        (
            group["observed"].to_numpy(dtype=float),
            group["predicted"].to_numpy(dtype=float),
        )
        for _, group in data.groupby("year", sort=True)
    ]
    if len(clusters) < 2:
        raise ValueError("Year-cluster bootstrap requires at least two test years")
    return clusters


def _core_metrics(observed, predicted) -> dict[str, float]:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "r2": float(r2_score(observed, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(observed, predicted))),
        "mae": float(np.mean(np.abs(observed - predicted))),
    }


def _derived_seed(seed: int, values: Sequence[object]) -> int:
    """Derive a stable group seed independent of DataFrame row ordering."""
    payload = repr((seed, *values)).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")
    return int((seed + offset) % (2**32 - 1))


def _validate_bootstrap_input(
    oof: pd.DataFrame,
    group_columns: Sequence[str],
    n_boot: int,
) -> None:
    required = {"year", "observed", "predicted", *group_columns}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"Bootstrap OOF is missing columns: {sorted(missing)}")
    if n_boot < 2:
        raise ValueError("n_boot must be at least 2")
    if oof.empty:
        raise ValueError("Cannot bootstrap an empty OOF frame")
