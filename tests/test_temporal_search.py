"""Tests for the nested GRU/TCN search (leakage, exactness, determinism)."""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from reproducible_benchmark.config import TARGET
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.history import prepare_loyo_fold
from reproducible_benchmark.temporal_data import build_temporal_split
from reproducible_benchmark.temporal_search import (
    SearchBudget, legacy_config, pooled_curve, prepare, sample_configs, train, tune_and_predict,
)
from reproducible_benchmark.temporal_tuned_models import CausalConv, tcn_receptive_field
from tests.test_temporal_models import _synthetic_matrix

TINY = SearchBudget(n_trials=2, n_finalists=1, finalist_seeds=1, n_seeds=2)


class CausalConvTests(unittest.TestCase):
    def test_matches_left_padded_conv1d(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(8, 5, 7)
        conv, shift = torch.nn.Conv1d(5, 6, 3, dilation=2), CausalConv(5, 6, 3, 2)
        with torch.no_grad():
            shift.linear.weight.copy_(conv.weight.permute(0, 2, 1).reshape(6, -1))
            shift.linear.bias.copy_(conv.bias)
        torch.testing.assert_close(shift(x), conv(F.pad(x, (4, 0))), atol=1e-5, rtol=1e-5)

    def test_output_ignores_future_steps(self) -> None:
        layer, x = CausalConv(3, 4, 3, 1), torch.randn(2, 3, 6)
        changed = x.clone()
        changed[:, :, 4:] += 10.0
        torch.testing.assert_close(layer(x)[:, :, :4], layer(changed)[:, :, :4])


class SearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = _synthetic_matrix()
        self.data.loc[self.data.index[::4], "elevation_m"] = np.nan
        self.date = FORECAST_DATES[2]
        self.split = build_temporal_split(self.data, self.date, with_nass=False)
        self.train, self.test = prepare_loyo_fold(self.data, 2005, target=TARGET)

    def test_prepare_uses_fit_rows_only(self) -> None:
        shifted = self.test.copy()
        shifted[list(self.split.static_features)] += 1e6
        shifted[TARGET] += 1e6
        a = prepare(self.train, self.test, self.split, indicators=True)
        b = prepare(self.train, shifted, self.split, indicators=True)
        np.testing.assert_array_equal(a.fit.static, b.fit.static)
        self.assertEqual((a.y_mean, a.y_std), (b.y_mean, b.y_std))
        self.assertEqual(a.fit.static.shape[1], self.split.n_static + 1)  # one indicator: elevation_m

    def test_configs_are_deterministic_and_respect_receptive_field(self) -> None:
        configs = sample_configs("tcn", 12, n_steps=8, seed=3)
        self.assertEqual(configs[0], legacy_config("tcn"))
        self.assertEqual(configs, sample_configs("tcn", 12, n_steps=8, seed=3))
        self.assertTrue(all(tcn_receptive_field(c.kernel, c.layers) >= 8 for c in configs))

    def test_refit_trains_exact_epoch_count(self) -> None:
        prepared = prepare(self.train, self.test, self.split, indicators=False)
        _, history = train(legacy_config("gru"), prepared, seed=0, epochs=7, validate=False)
        self.assertEqual(len(history["train_loss"]), 7)
        self.assertEqual(history["val_mse"], [])

    def test_every_optimizer_and_loss_option_trains(self) -> None:
        configs = sample_configs("gru", 32, n_steps=3, seed=0)
        self.assertEqual({c.optimizer for c in configs}, {"adam", "adamw"})
        self.assertEqual({c.loss for c in configs}, {"mse", "huber"})
        self.assertEqual({c.lr_decay for c in configs[1:]}, {1.0, 0.98, 0.95})
        for c in configs[1:]:  # decoupled (AdamW) decay needs a larger range than L2 (Adam)
            low, high = (1e-4, 1e-1) if c.optimizer == "adamw" else (1e-6, 1e-3)
            self.assertTrue(low <= c.weight_decay <= high, c)
        prepared = prepare(self.train, self.test, self.split, indicators=False)
        for optimizer in ("adam", "adamw"):
            for loss in ("mse", "huber"):
                cfg = replace(legacy_config("tcn"), optimizer=optimizer, loss=loss)
                _, history = train(cfg, prepared, seed=0, epochs=2, validate=False)
                self.assertTrue(np.isfinite(history["train_loss"]).all())

    def test_divergence_is_recorded_and_never_selected(self) -> None:
        prepared = prepare(self.train, self.test, self.split, indicators=False)
        cfg = replace(legacy_config("gru"), learning_rate=1e12, max_epochs=5, patience=2)
        _, history = train(cfg, prepared, seed=0)
        self.assertTrue(history["diverged"] or not np.isfinite(history["val_mse"]).all())
        curve = pooled_curve([[5.0, 4.0, 6.0], [np.inf]], [1, 1])
        self.assertTrue(np.isinf(curve).all())  # a diverged split disqualifies the config
        self.assertEqual(int(pooled_curve([[5.0, 4.0, 6.0], [3.0, 2.0]], [1, 1]).argmin()), 1)

    def test_outer_test_target_never_influences_predictions(self) -> None:
        for model, protocol in (("gru", "loyo"), ("tcn", "wf")):
            first = tune_and_predict(self.train, self.test, self.split, model, protocol, TINY, seed=1, config_seed=7)
            mutated = self.test.assign(**{TARGET: self.test[TARGET] * 3 + 50})
            second = tune_and_predict(self.train, mutated, self.split, model, protocol, TINY, seed=1, config_seed=7)
            np.testing.assert_array_equal(first["predictions"], second["predictions"])
            self.assertEqual(first["predictions"].shape, (TINY.n_seeds, len(self.test)))
            self.assertEqual(first["epochs"], len(first["final_train_curves"][0]))


class OuterFoldTests(unittest.TestCase):
    def test_real_outer_folds_match_legacy_counts_and_are_disjoint(self) -> None:
        from reproducible_benchmark.temporal_search_benchmark import outer_folds, outer_split

        for protocol, expected in (("loyo", 26), ("wf", 21), ("loso", 12)):
            folds = outer_folds(protocol)
            self.assertEqual(len(folds), expected, protocol)
            total = sum(len(outer_split(protocol, fold)[1]) for fold in folds)
            self.assertGreater(total, 0, protocol)  # outer_split itself rejects empty/overlapping splits


if __name__ == "__main__":
    unittest.main()
