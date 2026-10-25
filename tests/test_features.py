"""Tests for forecast issue dates and conservative feature availability."""

from __future__ import annotations

import unittest
from datetime import date

import pandas as pd

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.feature_selection import (
    SelectionConfig,
    end_of_season_candidate_features,
    select_features_train_only,
)
from reproducible_benchmark.features import FORECAST_DATES


class ForecastAvailabilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.by_label = {item.label: item for item in FORECAST_DATES}

    def test_issue_dates_and_observation_cutoffs_are_explicit(self) -> None:
        expected = {
            "Apr 1": (date(2025, 4, 1), date(2025, 3, 31), 0),
            "Jun 1": (date(2025, 6, 1), date(2025, 5, 31), 5),
            "Jul 1": (date(2025, 7, 1), date(2025, 6, 30), 6),
            "Aug 1": (date(2025, 8, 1), date(2025, 7, 31), 7),
            "Sep 1": (date(2025, 9, 1), date(2025, 8, 31), 8),
            "End of season": (date(2025, 12, 1), date(2025, 11, 30), 10),
        }
        for label, (issue_date, cutoff, max_month) in expected.items():
            with self.subTest(label=label):
                forecast = self.by_label[label]
                self.assertEqual(forecast.issue_date(2025), issue_date)
                self.assertEqual(forecast.observation_cutoff(2025), cutoff)
                self.assertEqual(forecast.max_month, max_month)

    def test_eventual_thresholds_are_not_admitted_before_completion(self) -> None:
        june = set(self.by_label["Jun 1"].nass_features)
        july = set(self.by_label["Jul 1"].nass_features)
        august = set(self.by_label["Aug 1"].nass_features)
        september = set(self.by_label["Sep 1"].nass_features)

        self.assertEqual(june, set())
        self.assertEqual(july, {"nass_wk_plant50", "nass_wk_plant90"})
        self.assertNotIn("nass_wk_silk50", august)
        self.assertIn("nass_cond_jul_gex", august)
        self.assertIn("nass_wk_silk50", september)
        self.assertIn("nass_cond_aug_gex", september)

    def test_nass_feature_sets_only_expand_through_the_season(self) -> None:
        previous: set[str] = set()
        for forecast in FORECAST_DATES:
            current = set(forecast.nass_features)
            self.assertTrue(previous <= current, forecast.label)
            previous = current

    def test_selection_provenance_reflects_feature_cap(self) -> None:
        data = pd.DataFrame({"feature": [1.0, 2.0], TARGET: [10.0, 20.0]})
        _, ranking = select_features_train_only(
            data, ["feature"], config=SelectionConfig(max_features=40)
        )
        self.assertEqual(
            set(ranking["selection_method"]),
            {"nested_rf_treeshap_top40_v1"},
        )

    def test_weekly_weather_is_explicitly_excluded_from_tabular_benchmark(self) -> None:
        data = pd.DataFrame(
            {
                "tmax_01": [1.0],
                "tmax_w01": [2.0],
                "yield_trend_past": [3.0],
            }
        )
        candidates = end_of_season_candidate_features(data)
        self.assertIn("tmax_01", candidates)
        self.assertNotIn("tmax_w01", candidates)


if __name__ == "__main__":
    unittest.main()
