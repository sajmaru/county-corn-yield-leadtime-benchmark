"""Tests for the nested tabular tuning (plan Section 15)."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.inner_cv import inner_splits
from reproducible_benchmark.sparse_linear import prepare_arrays
from reproducible_benchmark.tabular_tuning import (
    RIDGE_ALPHAS,
    V2,
    RidgeSearch,
    Screen,
    TabularBudget,
    _validation_curve,
    build_screen,
    sample_configs,
    tune_grid_model,
    tune_random_model,
)

TINY = TabularBudget(n_trials=3, n_finalists=2, finalist_seeds=1, final_seeds=2, rf_trees=10,
                     rf_search_trees=10, hgb_max_rounds=200, hgb_chunk=20, hgb_patience=40)


def synthetic_panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for state in ("17", "18", "19", "20", "26", "27"):
        for county in range(6):
            for year in range(2000, 2008):
                x = rng.normal(size=12)
                rows.append({"FIPS": f"{state}{county:03d}", "state_fips": state, "year": year,
                             **{f"x{i}": x[i] for i in range(12)},
                             TARGET: 150 + 8 * x[0] - 5 * x[1] + 3 * x[2] * x[3] + rng.normal()})
    return pd.DataFrame(rows)


class TabularTuningTests(unittest.TestCase):
    def setUp(self) -> None:
        data = synthetic_panel()
        self.features = [f"x{i}" for i in range(12)]
        self.train, self.test = data[data["state_fips"] != "17"], data[data["state_fips"] == "17"]

    def test_ridge_path_matches_sklearn_and_contains_v2_alpha(self) -> None:
        self.assertIn(1.0, RIDGE_ALPHAS)
        arrays = prepare_arrays(self.train, self.test, self.features, TARGET, "ridge")
        grid = [{"alpha": a} for a in (1e-3, 1.0, 37.0, 1e4)]
        predicted = RidgeSearch().predict_grid(arrays, grid).predictions
        for j, point in enumerate(grid):
            expected = Ridge(alpha=point["alpha"]).fit(arrays.x_fit, arrays.y_fit).predict(arrays.x_eval)
            np.testing.assert_allclose(predicted[:, j], expected, rtol=1e-9, atol=1e-9)

    def test_screen_depths_and_features(self) -> None:
        pool = [f"f{i}" for i in range(55)]
        screen = Screen(pool, pool[::-1], [], [pool[1:] + pool[:1]])
        self.assertEqual(screen.depths(), [20, 40, 55])  # 60/81/120/all collapse to the whole pool
        self.assertEqual(screen.paper_depth, 55)
        self.assertEqual(screen.features(55), pool)  # whole pool keeps the original order (legacy)
        self.assertEqual(screen.features(20), pool[::-1][:20])
        self.assertEqual(screen.features(20, split=0), pool[1:21])
        big = Screen([f"f{i}" for i in range(229)], [], [], [])
        self.assertEqual(big.depths(), [20, 40, 60, 81, 120, 229])

    def test_configs_start_with_v2_and_stay_in_space(self) -> None:
        screen = Screen([f"f{i}" for i in range(229)], [], [], [])
        for model in ("hgb", "rf"):
            configs = sample_configs(model, screen, 32, np.random.default_rng(7))
            self.assertEqual(configs[0], {**V2[model], "k": 81})
            self.assertEqual(configs, sample_configs(model, screen, 32, np.random.default_rng(7)))
            self.assertTrue(all(c["k"] in screen.depths() for c in configs))
        hgb = sample_configs("hgb", screen, 32, np.random.default_rng(7))[1:]
        self.assertTrue(all(0.01 <= c["learning_rate"] <= 0.3 and 0.3 <= c["max_features"] <= 1 for c in hgb))

    def test_hgb_curve_stops_on_patience(self) -> None:
        arrays = prepare_arrays(self.train, self.test, self.features, TARGET, "hgb")
        cfg = {**V2["hgb"], "learning_rate": 0.3, "k": 12}
        curve = _validation_curve("hgb", cfg, 0, (arrays.x_fit, arrays.y_fit, arrays.x_eval, arrays.y_eval), TINY)
        self.assertLess(len(curve), TINY.hgb_max_rounds)  # lr 0.3 overfits fast: patience stops it
        self.assertEqual(len(curve) % TINY.hgb_chunk, 0)

    def test_outer_test_targets_never_influence_tuning(self) -> None:
        mutated = self.test.assign(**{TARGET: self.test[TARGET] * -3 + 1000})
        for model in ("ridge", "hgb"):
            runs = []
            for test in (self.test, mutated):
                screen = build_screen(self.train, self.features, "loso")
                if model == "ridge":
                    runs.append(tune_grid_model(model, screen, self.train, test))
                else:
                    runs.append(tune_random_model(model, screen, self.train, test, TARGET, TINY, 1, 2))
            for name in ("tuned", "k81", "all"):
                first, second = runs[0]["pipelines"][name], runs[1]["pipelines"][name]
                self.assertEqual((first["k"], first["params"]), (second["k"], second["params"]))
                for a, b in zip(first["predictions"], second["predictions"]):
                    np.testing.assert_array_equal(a, b)

    def test_inner_rankings_use_only_inner_fit_rows(self) -> None:
        screen = build_screen(self.train, self.features, "loso")
        fit, val = inner_splits(self.train, "loso")[0]
        changed = self.train.copy()
        changed.loc[val.index, TARGET] = 0.0  # inner-validation targets of split 0
        self.assertEqual(build_screen(changed, self.features, "loso").inner_rankings[0], screen.inner_rankings[0])


if __name__ == "__main__":
    unittest.main()
