"""Leakage and pipeline tests for inner-CV-tuned L0 and SCAD models."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.cv import (
    leave_one_state_out_nested_selection,
    leave_one_year_out_nested_selection,
    set_fold_cache,
    walk_forward_nested_selection,
)
from reproducible_benchmark.history import rebuild_history_features
from reproducible_benchmark.inner_cv import inner_splits
from reproducible_benchmark.predictions import validate_oof_frame
from reproducible_benchmark.sparse_linear import (
    ScadConfig,
    fit_predict_sparse,
)

SIGNAL = ("x0", "x1", "x2")
FEATURES = [f"x{k}" for k in range(8)]


def county_panel(seed: int = 0) -> pd.DataFrame:
    """Three states x four counties x twelve years with a sparse linear signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for state in ("17", "19", "31"):
        for county in range(4):
            for year in range(2000, 2012):
                rows.append({"FIPS": f"{state}{county:03d}", "state_fips": state, "year": year})
    data = pd.DataFrame(rows)
    for name in FEATURES:
        data[name] = rng.normal(size=len(data))
    data[TARGET] = (
        150 + 12 * data["x0"] - 8 * data["x1"] + 5 * data["x2"] + rng.normal(size=len(data))
    )
    data.loc[rng.random(len(data)) < 0.05, "x5"] = np.nan
    return data


class InnerSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.train = county_panel()

    @staticmethod
    def _inner_train_for(frame: pd.DataFrame, held_out: set[int]) -> pd.DataFrame:
        return next(
            fit for fit, val in inner_splits(frame, "loyo") if set(val["year"]) == held_out
        )

    def test_loyo_inner_histories_exclude_validation_years(self) -> None:
        for _, val in inner_splits(self.train, "loyo"):
            held_out = set(val["year"])
            changed = self.train.copy()
            changed.loc[changed["year"].isin(held_out), TARGET] += 10_000
            pd.testing.assert_series_equal(
                self._inner_train_for(self.train, held_out)["yield_lag_mean5"],
                self._inner_train_for(changed, held_out)["yield_lag_mean5"],
            )

    def test_leakage_check_can_detect_unsafe_histories(self) -> None:
        changed = self.train.copy()
        changed.loc[changed["year"] == 2005, TARGET] += 10_000
        later = self.train["year"] == 2007
        unsafe = rebuild_history_features(self.train)["yield_lag_mean5"]
        unsafe_changed = rebuild_history_features(changed)["yield_lag_mean5"]
        self.assertFalse(np.allclose(unsafe[later], unsafe_changed[later]))

    def test_loyo_groups_partition_the_training_years(self) -> None:
        splits = inner_splits(self.train, "loyo")
        held_out = [set(val["year"]) for _, val in splits]
        self.assertEqual(len(splits), 5)
        self.assertEqual(set().union(*held_out), set(self.train["year"]))
        self.assertEqual(sum(len(years) for years in held_out), self.train["year"].nunique())

    def test_walk_forward_inner_training_is_strictly_earlier(self) -> None:
        splits = inner_splits(self.train, "wf")
        self.assertEqual([int(val["year"].iloc[0]) for _, val in splits], [2009, 2010, 2011])
        for fit, val in splits:
            self.assertEqual(val["year"].nunique(), 1)
            self.assertLess(fit["year"].max(), val["year"].iloc[0])

    def test_loso_inner_states_are_disjoint(self) -> None:
        for fit, val in inner_splits(self.train, "loso"):
            self.assertFalse(set(fit["state_fips"]) & set(val["state_fips"]))

    def test_unknown_protocol_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            inner_splits(self.train, "random")


class SparseTuningTests(unittest.TestCase):
    def setUp(self) -> None:
        data = county_panel()
        self.train = data[data["year"] < 2011]
        self.test = data[data["year"] == 2011]

    def test_l0_tuning_keeps_the_true_signal(self) -> None:
        _, pred, info = fit_predict_sparse(self.train, self.test, FEATURES, TARGET, "l0", "wf")
        # Minimum-MSE tuning targets prediction, so it may keep harmless noise
        # predictors once the signal is captured, but never drops the signal.
        self.assertGreaterEqual(json.loads(info["tuning_params"])["support_size"], len(SIGNAL))
        self.assertLess(np.sqrt(np.mean((pred - self.test[TARGET]) ** 2)), 1.5)

    def test_scad_tuning_is_sparse_and_converged(self) -> None:
        config = ScadConfig(gammas=(3.7, 10.0), n_lambdas=25)
        _, pred, info = fit_predict_sparse(
            self.train, self.test, FEATURES, TARGET, "scad", "loso", config
        )
        self.assertEqual(info["tuning_nonconverged_fits"], 0)
        self.assertLessEqual(info["tuning_n_nonzero"], 5)
        self.assertEqual(info["tuning_grid_size"], 50)
        self.assertLess(np.sqrt(np.mean((pred - self.test[TARGET]) ** 2)), 1.5)

    def test_outer_test_targets_never_influence_predictions(self) -> None:
        mutated = self.test.assign(**{TARGET: self.test[TARGET] + 10_000})
        for model in ("l0", "scad"):
            _, base, base_info = fit_predict_sparse(
                self.train, self.test, FEATURES, TARGET, model, "loyo"
            )
            _, again, again_info = fit_predict_sparse(
                self.train, mutated, FEATURES, TARGET, model, "loyo"
            )
            np.testing.assert_array_equal(base, again)
            self.assertEqual(base_info, again_info)

    def test_constant_predictors_are_ignored(self) -> None:
        train = self.train.assign(constant=1.0)
        test = self.test.assign(constant=1.0)
        _, pred, _ = fit_predict_sparse(train, test, FEATURES + ["constant"], TARGET, "l0", "wf")
        self.assertTrue(np.isfinite(pred).all())


class NestedPipelineTests(unittest.TestCase):
    def test_every_protocol_emits_valid_tuned_oof_records(self) -> None:
        data = county_panel()
        runners = (
            leave_one_year_out_nested_selection,
            walk_forward_nested_selection,
            leave_one_state_out_nested_selection,
        )
        for runner in runners:
            result = runner(data, FEATURES, model_name="l0", metadata={"experiment": "unit"})
            oof = pd.DataFrame(result["predictions"])
            validate_oof_frame(oof)
            self.assertTrue(oof["tuning_method"].eq("inner_cv_best_subset_swap_v1").all())
            self.assertTrue(all("tuning_params" in fold for fold in result["folds"]))
            self.assertGreater(result["r2"], 0.9)

    def test_fixed_models_keep_their_original_record_schema(self) -> None:
        result = leave_one_year_out_nested_selection(county_panel(), FEATURES, model_name="ridge")
        oof = pd.DataFrame(result["predictions"])
        self.assertFalse(any(column.startswith("tuning_") for column in oof.columns))

    def test_fold_cache_resumes_and_claimed_folds_are_skipped(self) -> None:
        data = county_panel()
        with tempfile.TemporaryDirectory() as tmp:
            folds = Path(tmp)
            set_fold_cache(folds)
            try:
                first = leave_one_year_out_nested_selection(data, FEATURES, model_name="l0")
                with patch("reproducible_benchmark.cv.select_features_train_only") as never:
                    again = leave_one_year_out_nested_selection(data, FEATURES, model_name="l0")
                never.assert_not_called()
                self.assertEqual(first["r2"], again["r2"])

                claimed = Path(tmp) / "claimed"
                set_fold_cache(claimed, claim=True)
                for year in data["year"].unique():
                    (claimed / f"loyo__{year}.lock").touch()
                leave_one_year_out_nested_selection(data, FEATURES, model_name="l0")
                self.assertEqual(list(claimed.glob("*.pkl")), [])
            finally:
                set_fold_cache(None)
            self.assertEqual(len(list(folds.glob("loyo__*.pkl"))), data["year"].nunique())


if __name__ == "__main__":
    unittest.main()
