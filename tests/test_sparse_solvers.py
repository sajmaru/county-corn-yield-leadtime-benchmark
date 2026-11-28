"""Correctness tests for the L0 best-subset and SCAD solvers."""

from __future__ import annotations

import itertools
import signal
import unittest

import numpy as np

from reproducible_benchmark.best_subset import best_subset_path
from reproducible_benchmark.scad import lambda_grid, scad_path


def _raise_timeout(signum, frame):
    raise TimeoutError("solver did not terminate")


def correlated_design(seed: int, n_rows: int = 400, n_features: int = 8):
    """Centered, unit-variance predictors with a low-rank correlation structure."""
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n_rows, 3))
    x = latent @ rng.normal(size=(3, n_features)) + 0.5 * rng.normal(size=(n_rows, n_features))
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    y = x[:, :3] @ np.array([3.0, -2.0, 1.5]) + 2.0 * rng.normal(size=n_rows)
    return x, y - y.mean()


def residual_sum_of_squares(x, y, support) -> float:
    cols = list(support)
    beta = np.linalg.lstsq(x[:, cols], y, rcond=None)[0]
    return float(np.sum((y - x[:, cols] @ beta) ** 2))


def gram_inputs(x, y):
    n_rows = len(y)
    return x.T @ x / n_rows, x.T @ y / n_rows


class BestSubsetTests(unittest.TestCase):
    def test_matches_exhaustive_search_on_small_designs(self) -> None:
        for seed in range(3):
            x, y = correlated_design(seed)
            path = best_subset_path(*gram_inputs(x, y))
            for size in range(1, x.shape[1] + 1):
                exhaustive = min(
                    residual_sum_of_squares(x, y, combo)
                    for combo in itertools.combinations(range(x.shape[1]), size)
                )
                found = residual_sum_of_squares(x, y, path.supports[size - 1])
                self.assertLessEqual(found, exhaustive * (1 + 1e-9), (seed, size))

    def test_every_support_is_swap_optimal(self) -> None:
        x, y = correlated_design(7, n_features=10)
        path = best_subset_path(*gram_inputs(x, y))
        for support in path.supports[:-1]:
            current = residual_sum_of_squares(x, y, support)
            outside = [j for j in range(x.shape[1]) if j not in support]
            for leaving, entering in itertools.product(support, outside):
                swapped = [k for k in support if k != leaving] + [entering]
                self.assertGreaterEqual(
                    residual_sum_of_squares(x, y, swapped), current * (1 - 1e-9)
                )

    def test_full_support_recovers_ordinary_least_squares(self) -> None:
        x, y = correlated_design(1)
        path = best_subset_path(*gram_inputs(x, y))
        ols = np.linalg.lstsq(x, y, rcond=None)[0]
        np.testing.assert_allclose(path.coef_for_size(x.shape[1]), ols, atol=1e-6)

    def test_coefficients_are_zero_outside_the_support(self) -> None:
        x, y = correlated_design(2)
        path = best_subset_path(*gram_inputs(x, y), max_size=4)
        for size, support in enumerate(path.supports, start=1):
            self.assertEqual(len(support), size)
            self.assertEqual(set(np.flatnonzero(path.coef_for_size(size))), set(support))

    def test_terminates_on_exactly_collinear_predictors(self) -> None:
        """Rank-deficient designs once made the swap search cycle forever."""
        rng = np.random.default_rng(11)
        base = rng.normal(size=(300, 6))
        x = np.hstack([base, base @ rng.normal(size=(6, 14))])
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        y = x[:, 0] - x[:, 3] + rng.normal(size=300)
        y -= y.mean()
        previous = signal.signal(signal.SIGALRM, _raise_timeout)
        signal.alarm(60)
        try:
            path = best_subset_path(*gram_inputs(x, y))
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        self.assertEqual(len(path.supports), x.shape[1])
        self.assertTrue(np.isfinite(path.coefs).all())

    def test_rejects_invalid_support_sizes(self) -> None:
        x, y = correlated_design(3)
        with self.assertRaises(ValueError):
            best_subset_path(*gram_inputs(x, y), max_size=0)
        with self.assertRaises(ValueError):
            best_subset_path(*gram_inputs(x, y), max_size=x.shape[1] + 1)


class ScadTests(unittest.TestCase):
    @staticmethod
    def orthonormal_design(n_rows: int = 200, n_features: int = 6):
        """Centered columns with ``X'X / n = I``, so SCAD has a closed form."""
        rng = np.random.default_rng(0)
        raw = rng.normal(size=(n_rows, n_features))
        q, _ = np.linalg.qr(raw - raw.mean(axis=0))
        x = q * np.sqrt(n_rows)
        y = x @ np.array([4.0, -2.5, 1.2, 0.6, 0.2, 0.0]) + rng.normal(size=n_rows)
        return x, y

    @staticmethod
    def scad_threshold(z: np.ndarray, penalty: float, gamma: float) -> np.ndarray:
        """Fan and Li (2001) univariate SCAD solution."""
        magnitude = np.abs(z)
        soft = np.sign(z) * np.maximum(magnitude - penalty, 0.0)
        middle = ((gamma - 1) * z - np.sign(z) * gamma * penalty) / (gamma - 2)
        return np.where(
            magnitude <= 2 * penalty, soft, np.where(magnitude <= gamma * penalty, middle, z)
        )

    def test_matches_closed_form_under_orthonormal_design(self) -> None:
        x, y = self.orthonormal_design()
        z = x.T @ (y - y.mean()) / len(y)
        for gamma in (2.5, 3.7, 10.0):
            lambdas = lambda_grid(x, y, n_lambdas=12, min_ratio=1e-2)
            path = scad_path(x, y, lambdas, gamma, tol=1e-10, max_iter=500)
            self.assertTrue(path.converged.all())
            for penalty, coef in zip(lambdas, path.coefs, strict=True):
                expected = self.scad_threshold(z, penalty, gamma)
                np.testing.assert_allclose(coef, expected, atol=1e-6)

    def test_largest_penalty_gives_the_null_model(self) -> None:
        x, y = self.orthonormal_design()
        lambdas = lambda_grid(x, y, n_lambdas=5, min_ratio=0.1)
        path = scad_path(x, y, lambdas, 3.7, tol=1e-8, max_iter=200)
        np.testing.assert_array_equal(path.coefs[0], np.zeros(x.shape[1]))

    def test_small_penalty_approaches_least_squares(self) -> None:
        x, y = correlated_design(4)
        lambdas = lambda_grid(x, y, n_lambdas=40, min_ratio=1e-5)
        path = scad_path(x, y, lambdas, 3.7, tol=1e-10, max_iter=500)
        ols = np.linalg.lstsq(x, y - y.mean(), rcond=None)[0]
        np.testing.assert_allclose(path.coefs[-1], ols, atol=1e-3)

    def test_rejects_gamma_that_voids_the_proximal_step(self) -> None:
        x, y = self.orthonormal_design()
        with self.assertRaises(ValueError):
            scad_path(x, y, np.array([0.1]), 2.0, tol=1e-6, max_iter=10)

    def test_rejects_unstandardized_inputs(self) -> None:
        x, y = self.orthonormal_design()
        with self.assertRaises(ValueError):
            scad_path(x * 3.0, y, np.array([0.1]), 3.7, tol=1e-6, max_iter=10)


if __name__ == "__main__":
    unittest.main()
