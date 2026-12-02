"""Tests for deterministic year-cluster uncertainty and paired date effects."""

from __future__ import annotations

import unittest

import pandas as pd
from pandas.testing import assert_frame_equal

from reproducible_benchmark.scripts.run_sparse_significance import holm
from reproducible_benchmark.uncertainty import (
    adjacent_date_effects,
    cluster_bootstrap_intervals,
    paired_model_difference,
    seed_mean_paired_difference,
)


class UncertaintyTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        for year in (2020, 2021, 2022):
            for fips, state, offset in (("17001", "17", 0), ("19001", "19", 10)):
                observed = 100 + (year - 2020) * 5 + offset
                for order, label, error in (
                    (2, "Jul 1", 10.0),
                    (3, "Aug 1", 0.0),
                    (4, "Sep 1", -1.0),
                ):
                    rows.append(
                        {
                            "FIPS": fips,
                            "state_fips": state,
                            "year": year,
                            "observed": observed,
                            "predicted": observed + error,
                            "protocol": "wf",
                            "fold": str(year),
                            "model": "hgb",
                            "experiment": "leadtime",
                            "variant": "with_nass",
                            "date_order": order,
                            "date_label": label,
                            "data_sha256": "synthetic",
                        }
                    )
        self.oof = pd.DataFrame(rows)

    def test_cluster_bootstrap_is_deterministic_and_clustered_by_year(self) -> None:
        july = self.oof[self.oof["date_label"] == "Jul 1"]
        first = cluster_bootstrap_intervals(
            july, group_columns=["model", "date_label"], n_boot=100, seed=7
        )
        second = cluster_bootstrap_intervals(
            july, group_columns=["model", "date_label"], n_boot=100, seed=7
        )
        assert_frame_equal(first, second)
        shuffled = cluster_bootstrap_intervals(
            july.sample(frac=1, random_state=99),
            group_columns=["model", "date_label"],
            n_boot=100,
            seed=7,
        )
        assert_frame_equal(first, shuffled)
        self.assertEqual(set(first["n_year_clusters"]), {3})
        self.assertEqual(set(first["metric"]), {"r2", "rmse", "mae"})

    def test_july_august_effect_is_paired_and_confirmatory(self) -> None:
        effects = adjacent_date_effects(self.oof, n_boot=100, seed=9)
        jul_aug = effects[
            (effects["early_date"] == "Jul 1")
            & (effects["late_date"] == "Aug 1")
        ]
        self.assertEqual(set(jul_aug["claim_scope"]), {"main_comparison_july_to_august"})
        self.assertEqual(set(jul_aug["n_matched"]), {6})
        self.assertGreater(jul_aug.loc[jul_aug["metric"] == "r2", "improvement"].iloc[0], 0)
        rmse = jul_aug[jul_aug["metric"] == "rmse"].iloc[0]
        self.assertGreater(rmse["improvement"], 0)
        self.assertGreater(rmse["improvement_ci_low"], 0)
        self.assertGreater(rmse["improvement_ci_high"], 0)

        aug_sep = effects[
            (effects["early_date"] == "Aug 1")
            & (effects["late_date"] == "Sep 1")
        ]
        self.assertEqual(set(aug_sep["claim_scope"]), {"exploratory"})

    def test_adjacent_effects_reject_missing_dates_or_rows(self) -> None:
        missing_date = self.oof[self.oof["date_label"] != "Aug 1"]
        with self.assertRaisesRegex(ValueError, "nonconsecutive"):
            adjacent_date_effects(missing_date, n_boot=20)

        missing_row = self.oof.drop(
            self.oof[
                (self.oof["date_label"] == "Aug 1")
                & (self.oof["FIPS"] == "17001")
                & (self.oof["year"] == 2020)
            ].index
        )
        with self.assertRaisesRegex(ValueError, "identical OOF rows"):
            adjacent_date_effects(missing_row, n_boot=20)

    def test_bootstrap_rejects_single_year(self) -> None:
        one_year = self.oof[
            (self.oof["year"] == 2020) & (self.oof["date_label"] == "Jul 1")
        ]
        with self.assertRaisesRegex(ValueError, "at least two"):
            cluster_bootstrap_intervals(
                one_year, group_columns=["model"], n_boot=20
            )

    def test_paired_model_difference_favors_better_challenger(self) -> None:
        reference = self.oof[self.oof["date_label"] == "Jul 1"]  # error 10
        challenger = self.oof[self.oof["date_label"] == "Aug 1"]  # error 0
        row = paired_model_difference(reference, challenger, n_boot=100, seed=3)
        self.assertEqual(row["n_matched"], 6)
        self.assertAlmostEqual(row["pooled_delta_rmse"], -10.0)
        self.assertLess(row["pooled_delta_rmse_ci_high"], 0)
        self.assertGreater(row["pooled_delta_r2"], 0)
        with self.assertRaisesRegex(ValueError, "identical OOF rows"):
            paired_model_difference(reference, challenger.iloc[1:], n_boot=20)

    def test_seed_mean_difference_averages_seed_pairs(self) -> None:
        reference = self.oof[self.oof["date_label"] == "Jul 1"]  # error 10
        good = self.oof[self.oof["date_label"] == "Aug 1"]  # error 0
        bad = good.assign(predicted=good["predicted"] + 4.0)  # error 4
        row = seed_mean_paired_difference([reference], [good, bad], n_boot=50, seed=3)
        self.assertEqual(row["n_seed_pairs"], 2)  # one deterministic reference, cycled
        self.assertAlmostEqual(row["pooled_delta_rmse"], ((0 - 10) + (4 - 10)) / 2)
        single = paired_model_difference(reference, good, n_boot=50, seed=3)
        same = seed_mean_paired_difference([reference, reference], [good, good], n_boot=50, seed=3)
        metrics = [k for k in single if k != "n_seed_pairs"]
        self.assertEqual({k: single[k] for k in metrics}, {k: same[k] for k in metrics})

    def test_holm_matches_hand_computation(self) -> None:
        adjusted = holm(pd.Series([0.01, 0.04, 0.03, 0.5]))
        self.assertEqual(adjusted.round(4).tolist(), [0.04, 0.09, 0.09, 0.5])


if __name__ == "__main__":
    unittest.main()
