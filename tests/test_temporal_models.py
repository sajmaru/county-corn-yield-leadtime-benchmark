"""Tests for the GRU/TCN temporal-model pilot infrastructure."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.predictions import validate_oof_frame
from reproducible_benchmark.temporal_cv import (
    evaluate_all_protocols_temporal,
    fit_predict_temporal,
    leave_one_state_out_temporal,
    leave_one_year_out_temporal,
    walk_forward_temporal,
)
from reproducible_benchmark.temporal_data import build_temporal_split, to_tensors
from reproducible_benchmark.temporal_models import TemporalModelConfig, build_temporal_model

FAST_CONFIG = TemporalModelConfig(
    hidden_size=4,
    tcn_channels=(4, 4),
    static_hidden=4,
    head_hidden=4,
    max_epochs=3,
    patience=2,
    batch_size=64,
)


def _synthetic_matrix() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for fips, state in (("17001", "17"), ("19001", "19"), ("29001", "29")):
        base = rng.normal(150, 5)
        for year in range(2000, 2010):
            row = {
                "FIPS": fips,
                "state_fips": state,
                "year": year,
                TARGET: base + (year - 2000) * 0.5 + rng.normal(0, 2),
                "lat": rng.normal(41, 1),
                "lon": rng.normal(-93, 1),
                "area_km2": rng.normal(1500, 50),
                "elevation_m": rng.normal(300, 10),
                "lgrip_irrigated_frac": rng.uniform(0, 1),
            }
            for month in range(1, 7):  # covers through Jul 1's max_month=6
                row[f"tmax_{month:02d}"] = rng.normal(20, 3)
                row[f"precip_{month:02d}"] = rng.normal(80, 10)
            row["vpd_01"] = rng.normal(1.0, 0.1)  # partial coverage: static fallback
            rows.append(row)
    return pd.DataFrame(rows)


class TemporalSplitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _synthetic_matrix()
        self.date = FORECAST_DATES[2]  # Jul 1, max_month=3 in this fixture's columns

    def test_complete_prefixes_become_temporal_channels(self) -> None:
        split = build_temporal_split(self.data, self.date, with_nass=False)
        self.assertIn("tmax", split.temporal_prefixes)
        self.assertIn("precip", split.temporal_prefixes)
        self.assertEqual(split.max_month, self.date.max_month)

    def test_partial_coverage_prefix_falls_back_to_static(self) -> None:
        split = build_temporal_split(self.data, self.date, with_nass=False)
        self.assertNotIn("vpd", split.temporal_prefixes)
        self.assertIn("vpd_01", split.static_features)

    def test_tensor_shapes_match_split(self) -> None:
        split = build_temporal_split(self.data, self.date, with_nass=False)
        temporal, static, t_means, s_means = to_tensors(self.data, split)
        self.assertEqual(temporal.shape, (len(self.data), split.max_month, split.n_channels))
        self.assertEqual(static.shape, (len(self.data), split.n_static))
        self.assertEqual(t_means.shape, (split.n_channels,))
        self.assertEqual(s_means.shape, (split.n_static,))

    def test_test_fold_reuses_training_fold_means(self) -> None:
        split = build_temporal_split(self.data, self.date, with_nass=False)
        train = self.data[self.data["year"] < 2008]
        test = self.data[self.data["year"] == 2008].copy()
        test.loc[test.index[0], "tmax_01"] = np.nan
        _, _, t_means, s_means = to_tensors(train, split)
        temporal_test, _, _, _ = to_tensors(test, split, temporal_means=t_means, static_means=s_means)
        self.assertAlmostEqual(
            float(temporal_test[0, 0, split.temporal_prefixes.index("tmax")]),
            float(t_means[0]),
            places=4,
        )


class TemporalModelTests(unittest.TestCase):
    def test_gru_and_tcn_produce_finite_predictions(self) -> None:
        for model_name in ("gru", "tcn"):
            model = build_temporal_model(model_name, n_channels=2, n_static=3, config=FAST_CONFIG)
            temporal = __import__("torch").randn(5, 3, 2)
            static = __import__("torch").randn(5, 3)
            output = model(temporal, static)
            self.assertEqual(output.shape, (5,))
            self.assertTrue(__import__("torch").isfinite(output).all())

    def test_unknown_model_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_temporal_model("lstm", 2, 3, FAST_CONFIG)


class TemporalWalkForwardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _synthetic_matrix()
        self.date = FORECAST_DATES[2]

    def test_fit_predict_temporal_matches_test_fold_length(self) -> None:
        split = build_temporal_split(self.data, self.date, with_nass=False)
        train = self.data[self.data["year"] < 2008]
        test = self.data[self.data["year"] == 2008]
        y_test, pred = fit_predict_temporal(train, test, split, "gru", FAST_CONFIG)
        self.assertEqual(len(y_test), len(test))
        self.assertEqual(len(pred), len(test))
        self.assertTrue(np.isfinite(pred).all())

    def test_validation_split_never_includes_held_out_test_year(self) -> None:
        from reproducible_benchmark.temporal_cv import _split_fit_validation

        train = self.data[self.data["year"] < 2008]
        fit_mask, val_mask = _split_fit_validation(train)
        self.assertFalse((fit_mask & val_mask).any())
        self.assertTrue(fit_mask.sum() + val_mask.sum() == len(train))

    def test_walk_forward_temporal_produces_valid_oof(self) -> None:
        result = walk_forward_temporal(
            self.data,
            self.date,
            "gru",
            with_nass=False,
            min_train_years=5,
            config=FAST_CONFIG,
            metadata={"variant": "with_nass", "date_label": self.date.label, "date_order": 2},
        )
        oof = pd.DataFrame(result["predictions"])
        validate_oof_frame(oof)
        expected_years = [year for year in range(2000, 2010) if year >= 2005]
        self.assertEqual(sorted(oof["year"].unique()), expected_years)
        self.assertEqual(set(oof["protocol"]), {"wf"})
        self.assertEqual(set(oof["model"]), {"gru"})

    def test_no_clean_monthly_channels_raises(self) -> None:
        sparse = self.data.drop(columns=[c for c in self.data.columns if c.startswith("precip_")])
        sparse = sparse.drop(columns=[c for c in sparse.columns if c.startswith("tmax_")])
        with self.assertRaises(ValueError):
            walk_forward_temporal(sparse, self.date, "gru", with_nass=False, config=FAST_CONFIG)

    def test_leave_one_year_out_temporal_covers_every_year(self) -> None:
        result = leave_one_year_out_temporal(
            self.data,
            self.date,
            "gru",
            with_nass=False,
            config=FAST_CONFIG,
            metadata={"variant": "with_nass", "date_label": self.date.label, "date_order": 2},
        )
        oof = pd.DataFrame(result["predictions"])
        validate_oof_frame(oof)
        self.assertEqual(sorted(oof["year"].unique()), list(range(2000, 2010)))
        self.assertEqual(set(oof["protocol"]), {"loyo"})

    def test_leave_one_state_out_temporal_covers_every_state(self) -> None:
        result = leave_one_state_out_temporal(
            self.data,
            self.date,
            "gru",
            with_nass=False,
            config=FAST_CONFIG,
            metadata={"variant": "with_nass", "date_label": self.date.label, "date_order": 2},
        )
        oof = pd.DataFrame(result["predictions"])
        validate_oof_frame(oof)
        self.assertEqual(set(oof["protocol"]), {"loso"})
        self.assertEqual(set(oof["fold"]), {"17", "19", "29"})

    def test_evaluate_all_protocols_temporal_returns_three_protocols(self) -> None:
        results = evaluate_all_protocols_temporal(
            self.data,
            self.date,
            "tcn",
            with_nass=False,
            config=FAST_CONFIG,
            metadata={"variant": "with_nass", "date_label": self.date.label, "date_order": 2},
        )
        self.assertEqual(set(results.keys()), {"loyo", "wf", "loso"})
        for protocol, result in results.items():
            oof = pd.DataFrame(result["predictions"])
            validate_oof_frame(oof)
            self.assertEqual(set(oof["protocol"]), {protocol})


if __name__ == "__main__":
    unittest.main()
