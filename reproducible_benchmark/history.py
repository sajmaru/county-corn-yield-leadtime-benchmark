"""Fold-safe historical-yield feature construction.

Historical predictors are target-derived, so row-wise ``shift(1)`` is not enough
for leave-one-year-out evaluation. When a year is held out, its yields must also
be excluded from the histories of every later training row.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

from .config import PAST_TREND, TARGET

HISTORY_FEATURES = (
    PAST_TREND,
    "yield_lag_mean5",
    "yield_lag_std5",
    "yield_lag_trend",
)
MIN_HISTORY = 3
RECENT_OBSERVATIONS = 5


def rebuild_history_features(
    data: pd.DataFrame,
    excluded_years: Collection[int] = (),
    target: str = TARGET,
) -> pd.DataFrame:
    """Return ``data`` with target-derived histories rebuilt safely.

    Every row uses only earlier observations from the same county. Years in
    ``excluded_years`` cannot contribute source yields to any row, including
    later training rows. The five-year features use the previous five observed
    yields, matching the released matrix's rolling-observation semantics.
    """
    required = {"FIPS", "year", target}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Cannot build yield history; missing columns: {sorted(missing)}")
    if data.duplicated(["FIPS", "year"]).any():
        raise ValueError("Historical features require one row per FIPS-year.")

    rebuilt = data.copy()
    for feature in HISTORY_FEATURES:
        rebuilt[feature] = np.nan

    excluded = {int(year) for year in excluded_years}
    for _, county in rebuilt.groupby("FIPS", sort=False):
        county = county.sort_values("year")
        source = county.loc[~county["year"].isin(excluded), ["year", target]].dropna()
        source_years = source["year"].to_numpy(dtype=float)
        source_yields = source[target].to_numpy(dtype=float)

        for row_index, row_year in zip(county.index, county["year"].to_numpy(dtype=float)):
            prior = source_years < row_year
            prior_years = source_years[prior]
            prior_yields = source_yields[prior]
            if len(prior_yields) < MIN_HISTORY:
                continue

            recent_yields = prior_yields[-RECENT_OBSERVATIONS:]
            rebuilt.at[row_index, PAST_TREND] = _trend_prediction(
                prior_years,
                prior_yields,
                row_year,
            )
            rebuilt.at[row_index, "yield_lag_mean5"] = float(np.mean(recent_yields))
            rebuilt.at[row_index, "yield_lag_std5"] = float(np.std(recent_yields, ddof=1))
            rebuilt.at[row_index, "yield_lag_trend"] = _observation_slope(recent_yields)

    return rebuilt


def prepare_loyo_fold(
    data: pd.DataFrame,
    held_out_year: int,
    target: str = TARGET,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a LOYO split whose histories cannot use the held-out targets."""
    fold_data = rebuild_history_features(
        data,
        excluded_years={int(held_out_year)},
        target=target,
    )
    train = fold_data[fold_data["year"] != held_out_year]
    test = fold_data[fold_data["year"] == held_out_year]
    return train, test


def _trend_prediction(years: np.ndarray, yields: np.ndarray, target_year: float) -> float:
    """Fit the all-prior-year county trend and extrapolate to ``target_year``."""
    centered_years = years - years.mean()
    slope, intercept = np.polyfit(centered_years, yields, deg=1)
    return float(slope * (target_year - years.mean()) + intercept)


def _observation_slope(yields: np.ndarray) -> float:
    """Return the slope across the previous observed yields."""
    positions = np.arange(len(yields), dtype=float)
    return float(np.polyfit(positions, yields, deg=1)[0])
