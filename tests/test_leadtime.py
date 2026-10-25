"""Tests for multi-model lead-time result assembly."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.leadtime_paper import build_nass_gap, run_detailed_leadtime
from reproducible_benchmark.predictions import prediction_rows


class LeadtimeAssemblyTests(unittest.TestCase):
    def test_detailed_leadtime_emits_all_three_models(self) -> None:
        data = pd.DataFrame(
            {
                "FIPS": ["17001"],
                "state_fips": ["17"],
                "year": [2025],
                TARGET: [200.0],
                "x": [1.0],
            }
        )

        def fake_evaluate(frame, candidates, target, model, **kwargs):
            metadata = kwargs["metadata"]
            result = {}
            for protocol, fold in (("loyo", 2025), ("wf", 2025), ("loso", "17")):
                result[protocol] = {
                    "r2": 0.5,
                    "rmse": 10.0,
                    "mae": 8.0,
                    "r": 0.8,
                    "mbe": 0.0,
                    "rrmse": 5.0,
                    "folds": [
                        {
                            "fold": fold,
                            "n": 1,
                            "r2": 0.5,
                            "n_candidates": 1,
                            "n_selected": 1,
                        }
                    ],
                    "selection_rows": [],
                    "predictions": prediction_rows(
                        frame,
                        [200.0],
                        protocol=protocol,
                        fold=fold,
                        model=model,
                        metadata={
                            **metadata,
                            "n_train": 1,
                            "n_test": 1,
                            "train_year_min": 2024,
                            "train_year_max": 2024,
                            "n_candidates": 1,
                            "n_selected": 1,
                        },
                    ),
                }
            return result

        with (
            patch(
                "reproducible_benchmark.leadtime_paper.FORECAST_DATES",
                [FORECAST_DATES[0]],
            ),
            patch(
                "reproducible_benchmark.leadtime_paper.leadtime_features",
                return_value=["x"],
            ),
            patch(
                "reproducible_benchmark.leadtime_paper.evaluate_all_protocols_nested_selection",
                side_effect=fake_evaluate,
            ),
        ):
            results, _, gap, _, oof = run_detailed_leadtime(data)

        self.assertEqual(set(results["model"]), {"ridge", "rf", "hgb"})
        self.assertEqual(len(results), 4)
        self.assertEqual(len(gap), 1)
        self.assertEqual(set(oof["model"]), {"ridge", "rf", "hgb"})

    def test_crop_report_gap_is_matched_within_model(self) -> None:
        rows = []
        for model, with_score, without_score in (
            ("ridge", 0.4, 0.3),
            ("hgb", 0.7, 0.5),
        ):
            for variant, score in (
                ("with_nass", with_score),
                ("no_nass", without_score),
            ):
                rows.append(
                    {
                        "model": model,
                        "date_label": "Aug 1",
                        "date_order": 3,
                        "lead_months": 2,
                        "variant": variant,
                        "loyo_r2": score,
                        "wf_r2": score - 0.05,
                        "loyo_rmse": 20 - score,
                        "n_features": 10 if variant == "with_nass" else 8,
                    }
                )
        gap = build_nass_gap(pd.DataFrame(rows))
        self.assertEqual(len(gap), 2)
        lookup = gap.set_index("model")
        self.assertAlmostEqual(lookup.loc["ridge", "loyo_delta_r2"], 0.1)
        self.assertAlmostEqual(lookup.loc["hgb", "loyo_delta_r2"], 0.2)


if __name__ == "__main__":
    unittest.main()
