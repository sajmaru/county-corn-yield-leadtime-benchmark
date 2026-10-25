"""Tests for OOF records and common-sample historical baselines."""

from __future__ import annotations

import unittest

import pandas as pd

from reproducible_benchmark.baselines import (
    compare_models_on_baseline_sample,
    historical_wf_baselines,
)
from reproducible_benchmark.config import TARGET
from reproducible_benchmark.cv import leave_one_year_out
from reproducible_benchmark.predictions import prediction_rows, validate_oof_frame


class PredictionRecordTests(unittest.TestCase):
    def setUp(self) -> None:
        self.test_rows = pd.DataFrame(
            {
                "FIPS": ["19001", "17001"],
                "year": [2025, 2025],
                "state_fips": ["19", "17"],
                TARGET: [200.0, 180.0],
            }
        )

    def test_prediction_rows_preserve_identity_and_order(self) -> None:
        rows = prediction_rows(
            self.test_rows,
            [201.0, 179.0],
            protocol="wf",
            fold=2025,
            model="hgb",
            metadata={"experiment": "unit", "variant": "with_crop_reports"},
        )
        frame = pd.DataFrame(rows)
        validate_oof_frame(frame)
        self.assertEqual(frame["FIPS"].tolist(), ["19001", "17001"])
        self.assertEqual(frame["residual"].tolist(), [1.0, -1.0])
        self.assertEqual(frame["absolute_error"].tolist(), [1.0, 1.0])

    def test_cv_returns_one_oof_record_per_test_identity(self) -> None:
        data = pd.DataFrame(
            {
                "FIPS": ["19001"] * 3 + ["17001"] * 3,
                "year": [2020, 2021, 2022] * 2,
                "state_fips": ["19"] * 3 + ["17"] * 3,
                TARGET: [100, 110, 120, 90, 100, 110],
                "feature": [1, 2, 3, 1, 2, 3],
            }
        )
        result = leave_one_year_out(data, ["feature"], model_name="ridge")
        oof = pd.DataFrame(result["predictions"])
        validate_oof_frame(oof)
        self.assertEqual(len(oof), len(data))
        self.assertEqual(oof[["FIPS", "year"]].drop_duplicates().shape[0], len(data))

    def test_metadata_cannot_overwrite_canonical_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "canonical fields"):
            prediction_rows(
                self.test_rows,
                [201.0, 179.0],
                protocol="wf",
                fold=2025,
                model="hgb",
                metadata={"FIPS": "evil"},
            )

    def test_fold_identity_mismatch_is_rejected(self) -> None:
        frame = pd.DataFrame(
            prediction_rows(
                self.test_rows,
                [201.0, 179.0],
                protocol="wf",
                fold=2025,
                model="hgb",
                metadata={"experiment": "unit"},
            )
        )
        frame.loc[0, "fold"] = "2024"
        with self.assertRaisesRegex(ValueError, "fold"):
            validate_oof_frame(frame)

    def test_prediction_length_mismatch_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "length"):
            prediction_rows(
                self.test_rows,
                [201.0],
                protocol="wf",
                fold=2025,
                model="hgb",
            )


class HistoricalBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = pd.DataFrame(
            {
                "FIPS": ["19001"] * 7 + ["17001"] * 7,
                "state_fips": ["19"] * 7 + ["17"] * 7,
                "year": list(range(2000, 2007)) * 2,
                TARGET: [10, 20, 30, 40, 50, 60, 70, 15, 25, 35, 45, 55, 65, 75],
            }
        )

    def test_baselines_use_one_identical_five_observation_sample(self) -> None:
        summary, oof = historical_wf_baselines(self.data)
        identities = {
            model: set(zip(group["FIPS"], group["year"]))
            for model, group in oof.groupby("model")
        }
        self.assertEqual(len(identities), 3)
        self.assertTrue(all(value == next(iter(identities.values())) for value in identities.values()))
        self.assertEqual({len(value) for value in identities.values()}, {4})
        self.assertEqual(set(summary["n"]), {4})

        row = oof[(oof["FIPS"] == "19001") & (oof["year"] == 2005)]
        predictions = row.set_index("model")["predicted"].to_dict()
        self.assertEqual(predictions["baseline_previous_observation"], 50.0)
        self.assertEqual(predictions["baseline_mean5_observations"], 30.0)
        self.assertAlmostEqual(predictions["baseline_past_trend"], 60.0)

    def test_model_comparison_uses_exact_baseline_sample(self) -> None:
        _, baseline = historical_wf_baselines(self.data)
        model = baseline[baseline["model"] == "baseline_mean5_observations"].copy()
        model["model"] = "hgb"
        model["experiment"] = "model_comparison"
        model["variant"] = "with_crop_reports"
        model["predicted"] = model["observed"]

        comparison = compare_models_on_baseline_sample(model, baseline)
        self.assertEqual(comparison.loc[0, "n"], 4)
        self.assertEqual(comparison.loc[0, "r2"], 1.0)
        self.assertEqual(
            comparison.loc[0, "comparison_sample"],
            "common_five_observation_history",
        )

    def test_stale_model_oof_is_rejected(self) -> None:
        _, baseline = historical_wf_baselines(self.data, data_sha256="current")
        model = baseline[baseline["model"] == "baseline_mean5_observations"].copy()
        model["model"] = "hgb"
        model["experiment"] = "model_comparison"
        model["variant"] = "with_crop_reports"
        model["data_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "different input matrices"):
            compare_models_on_baseline_sample(model, baseline)

    def test_future_target_mutation_cannot_change_baseline_predictions(self) -> None:
        _, baseline = historical_wf_baselines(self.data)
        mutated_data = self.data.copy()
        mutated_data.loc[mutated_data["year"] == 2006, TARGET] += 10_000
        _, mutated = historical_wf_baselines(mutated_data)

        keys = ["model", "FIPS", "year"]
        baseline_predictions = baseline.sort_values(keys)[keys + ["predicted"]].reset_index(drop=True)
        mutated_predictions = mutated.sort_values(keys)[keys + ["predicted"]].reset_index(drop=True)
        pd.testing.assert_frame_equal(baseline_predictions, mutated_predictions)


if __name__ == "__main__":
    unittest.main()
