"""Training-fold-only preprocessing shared by every tabular estimator."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import TARGET

# Linear estimators receive standardized predictors; tree models keep raw scales.
STANDARDIZED_MODELS = frozenset({"ridge", "l0", "scad"})


def prepare_xy(
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    target: str = TARGET,
    model_name: str = "hgb",
):
    """Build train/test arrays with training-fold-only imputation.

    Missing values are replaced by training-fold means. Models listed in
    ``STANDARDIZED_MODELS`` also receive predictors standardized with
    training-fold statistics. Tree models keep original scales.
    """
    x_train = train[features].to_numpy(dtype=float, copy=True)
    y_train = train[target].to_numpy(dtype=float, copy=True)
    x_test = test[features].to_numpy(dtype=float, copy=True)
    y_test = test[target].to_numpy(dtype=float, copy=True)

    means = np.nanmean(x_train, axis=0)
    means = np.where(np.isnan(means), 0.0, means)
    for col in range(x_train.shape[1]):
        x_train[np.isnan(x_train[:, col]), col] = means[col]
        x_test[np.isnan(x_test[:, col]), col] = means[col]

    if model_name in STANDARDIZED_MODELS:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        x_test = scaler.transform(x_test)

    return x_train, y_train, x_test, y_test
