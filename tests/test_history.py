"""Tests for fold-safe historical-yield feature construction."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from reproducible_benchmark.config import PAST_TREND, TARGET
from reproducible_benchmark.cv import (
    leave_one_year_out,
    leave_one_year_out_nested_selection,
)
from reproducible_benchmark.history import (
    HISTORY_FEATURES,
    prepare_loyo_fold,
    rebuild_history_features,
)


class HistoryFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "FIPS": ["19001"] * 7 + ["17001"] * 7,
                "year": list(range(2008, 2015)) * 2,
                TARGET: [10, 20, 30, 40, 50, 60, 70, 15, 25, 35, 45, 55, 65, 75],
                "state_fips": ["19"] * 7 + ["17"] * 7,
            }
        )

    def test_regular_history_matches_previous_observation_semantics(self) -> None:
        rebuilt = rebuild_history_features(self.data)
        row = rebuilt[(rebuilt["FIPS"] == "19001") & (rebuilt["year"] == 2014)].iloc[0]

        self.assertAlmostEqual(row["yield_lag_mean5"], 40.0)
        self.assertAlmostEqual(row["yield_lag_std5"], np.std([20, 30, 40, 50, 60], ddof=1))
        self.assertAlmostEqual(row["yield_lag_trend"], 10.0)
        self.assertAlmostEqual(row[PAST_TREND], 70.0)

    def test_loyo_mutation_cannot_change_later_training_histories(self) -> None:
        """Changing held-out 2012 targets must not affect 2013+ training rows."""
        baseline_train, _ = prepare_loyo_fold(self.data, 2012)
        mutated = self.data.copy()
        mutated.loc[mutated["year"] == 2012, TARGET] += 10_000
        mutated_train, _ = prepare_loyo_fold(mutated, 2012)

        columns = ["FIPS", "year", *HISTORY_FEATURES]
        baseline = baseline_train[columns].sort_values(["FIPS", "year"]).reset_index(drop=True)
        changed = mutated_train[columns].sort_values(["FIPS", "year"]).reset_index(drop=True)
        assert_frame_equal(baseline, changed)

        unsafe_baseline = rebuild_history_features(self.data)
        unsafe_mutated = rebuild_history_features(mutated)
        later = (unsafe_baseline["FIPS"] == "19001") & (unsafe_baseline["year"] == 2013)
        self.assertNotEqual(
            unsafe_baseline.loc[later, "yield_lag_mean5"].iloc[0],
            unsafe_mutated.loc[later, "yield_lag_mean5"].iloc[0],
            "The adversarial test must be capable of detecting the original leakage.",
        )

    def test_cv_entry_point_uses_fold_safe_loyo_histories(self) -> None:
        def capture_2013_history(frame: pd.DataFrame) -> float:
            captured: list[float] = []

            def fake_fit(train, test, features, target, model_name, protocol):
                if int(test["year"].iloc[0]) == 2012:
                    row = train[(train["FIPS"] == "19001") & (train["year"] == 2013)]
                    captured.append(float(row["yield_lag_mean5"].iloc[0]))
                truth = test[target].to_numpy(dtype=float)
                return truth, truth.copy(), {}

            with patch("reproducible_benchmark.cv._fit_predict", side_effect=fake_fit):
                leave_one_year_out(frame, ["yield_lag_mean5"])
            return captured[0]

        baseline = capture_2013_history(self.data)
        mutated = self.data.copy()
        mutated.loc[mutated["year"] == 2012, TARGET] += 10_000
        self.assertEqual(baseline, capture_2013_history(mutated))

    def test_nested_cv_entry_point_uses_fold_safe_loyo_histories(self) -> None:
        def capture_2013_history(frame: pd.DataFrame) -> float:
            captured: list[float] = []

            def fake_fit(train, test, candidates, target, model_name, config, protocol):
                if int(test["year"].iloc[0]) == 2012:
                    row = train[(train["FIPS"] == "19001") & (train["year"] == 2013)]
                    captured.append(float(row["yield_lag_mean5"].iloc[0]))
                truth = test[target].to_numpy(dtype=float)
                ranking = pd.DataFrame(
                    {
                        "feature": candidates,
                        "rank": range(1, len(candidates) + 1),
                        "importance": np.nan,
                        "selected": True,
                        "selection_method": "test",
                    }
                )
                return truth, truth.copy(), candidates, ranking, {}

            with patch(
                "reproducible_benchmark.cv._fit_predict_with_selected",
                side_effect=fake_fit,
            ):
                leave_one_year_out_nested_selection(frame, ["yield_lag_mean5"])
            return captured[0]

        baseline = capture_2013_history(self.data)
        mutated = self.data.copy()
        mutated.loc[mutated["year"] == 2012, TARGET] += 10_000
        self.assertEqual(baseline, capture_2013_history(mutated))

    def test_held_out_row_uses_only_earlier_nonexcluded_yields(self) -> None:
        _, test = prepare_loyo_fold(self.data, 2012)
        row = test[test["FIPS"] == "19001"].iloc[0]

        self.assertAlmostEqual(row["yield_lag_mean5"], 25.0)
        self.assertAlmostEqual(row["yield_lag_trend"], 10.0)
        self.assertAlmostEqual(row[PAST_TREND], 50.0)

    def test_sparse_history_remains_missing(self) -> None:
        rebuilt = rebuild_history_features(self.data)
        row = rebuilt[(rebuilt["FIPS"] == "19001") & (rebuilt["year"] == 2010)].iloc[0]
        self.assertTrue(all(pd.isna(row[feature]) for feature in HISTORY_FEATURES))

    def test_five_year_features_mean_five_observations_despite_year_gaps(self) -> None:
        gapped = pd.DataFrame(
            {
                "FIPS": ["19001"] * 6,
                "year": [2000, 2002, 2005, 2009, 2010, 2014],
                TARGET: [10, 20, 30, 40, 50, 60],
            }
        )
        rebuilt = rebuild_history_features(gapped)
        row = rebuilt[rebuilt["year"] == 2014].iloc[0]
        self.assertAlmostEqual(row["yield_lag_mean5"], 30.0)
        self.assertAlmostEqual(row["yield_lag_trend"], 10.0)

    def test_future_target_cannot_change_walk_forward_history(self) -> None:
        baseline = rebuild_history_features(self.data)
        mutated = self.data.copy()
        mutated.loc[mutated["year"] == 2014, TARGET] += 10_000
        changed = rebuild_history_features(mutated)
        through_2014 = baseline["year"] <= 2014
        assert_frame_equal(
            baseline.loc[through_2014, list(HISTORY_FEATURES)],
            changed.loc[through_2014, list(HISTORY_FEATURES)],
        )

    def test_custom_target_is_used_for_history_source(self) -> None:
        custom = self.data.assign(custom_target=self.data[TARGET] * 2)
        rebuilt = rebuild_history_features(custom, target="custom_target")
        row = rebuilt[(rebuilt["FIPS"] == "19001") & (rebuilt["year"] == 2014)].iloc[0]
        self.assertAlmostEqual(row["yield_lag_mean5"], 80.0)

    def test_duplicate_county_year_is_rejected(self) -> None:
        duplicated = pd.concat([self.data, self.data.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "one row per FIPS-year"):
            rebuild_history_features(duplicated)


if __name__ == "__main__":
    unittest.main()
