"""SCAD-penalized least-squares paths using skglm coordinate descent.

The objective, matching ``skglm.penalties.SCAD``, is

    (1 / 2n) ||y - X beta||^2 + sum_j SCAD(beta_j; lambda, gamma)

Here SCAD is the smoothly clipped absolute deviation penalty of Fan and Li
(2001). Predictors and target are centered before fitting, so the unpenalized
intercept equals the training-target mean.

SCAD is nonconvex. Each path therefore starts at the null model for the largest
penalty and warm-starts every smaller penalty from the previous solution. This
is the standard pathwise strategy, and returns stationary points rather than
certified global minima.

For speed, the least-squares term is compressed with a thin QR decomposition,
``X = QR``. Then ``||y - X beta||^2 = ||Q'y - R beta||^2 + const``, so skglm
solves the same objective, with the same gradients and convergence criterion,
on ``k = min(n, p)`` rows instead of ``n``. This matters with about 20,000
county-years and correlated monthly predictors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skglm import GeneralizedLinearEstimator
from skglm.datafits import Quadratic
from skglm.penalties import SCAD
from skglm.solvers import AndersonCD

# skglm's SCAD proximal operator is exact when gamma > 1 + step size. Inputs are
# standardized to unit variance, so every coordinate step size is 1.
MIN_GAMMA_EXCLUSIVE = 2.0
MAX_EPOCHS = 1000


@dataclass(frozen=True)
class ScadPath:
    """Coefficients along a decreasing penalty path for one gamma."""

    lambdas: np.ndarray
    coefs: np.ndarray
    converged: np.ndarray
    n_iter: np.ndarray


def lambda_grid(x: np.ndarray, y: np.ndarray, n_lambdas: int, min_ratio: float) -> np.ndarray:
    """Return a decreasing log-spaced grid starting at the null-model penalty.

    For centered data, every coefficient is zero once ``lambda`` reaches
    ``max_j |x_j' y| / n``. The SCAD derivative equals ``lambda`` near zero, so
    this threshold is the same as for the lasso.
    """
    centered = y - y.mean()
    lambda_max = float(np.max(np.abs(x.T @ centered)) / len(centered))
    if lambda_max <= 0:
        raise ValueError("The target is constant or uncorrelated with every predictor.")
    return lambda_max * np.logspace(0.0, np.log10(min_ratio), n_lambdas)


def scad_path(
    x: np.ndarray,
    y: np.ndarray,
    lambdas: np.ndarray,
    gamma: float,
    tol: float,
    max_iter: int,
    max_epochs: int = MAX_EPOCHS,
) -> ScadPath:
    """Fit a warm-started SCAD path on centered, unit-variance predictors.

    Work per penalty is bounded by ``max_iter * max_epochs`` coordinate sweeps.
    skglm's own default of 50,000 epochs per iteration is effectively unbounded
    for nonconvex, ill-conditioned folds, so a point that cannot reach ``tol``
    is reported through ``ScadPath.converged`` instead of running for hours.
    """
    if gamma <= MIN_GAMMA_EXCLUSIVE:
        raise ValueError(f"SCAD gamma must exceed {MIN_GAMMA_EXCLUSIVE}, got {gamma}")
    _check_standardized(x)
    x_small, y_small = _compress(x, y - y.mean())
    estimator = GeneralizedLinearEstimator(
        datafit=Quadratic(),
        penalty=SCAD(float(lambdas[0]), gamma),
        solver=AndersonCD(
            tol=tol,
            max_iter=max_iter,
            max_epochs=max_epochs,
            fit_intercept=False,
            warm_start=True,
        ),
    )
    coefs = np.zeros((len(lambdas), x.shape[1]))
    converged = np.zeros(len(lambdas), dtype=bool)
    n_iter = np.zeros(len(lambdas), dtype=int)
    for index, penalty in enumerate(lambdas):
        estimator.penalty = SCAD(float(penalty), gamma)
        estimator.fit(x_small, y_small)
        coefs[index] = estimator.coef_
        converged[index] = float(estimator.stop_crit_) <= tol
        n_iter[index] = int(estimator.n_iter_)
    return ScadPath(np.asarray(lambdas, dtype=float), coefs, converged, n_iter)


def _compress(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X~, y~)`` with ``(1/2k)||y~ - X~b||^2 = (1/2n)||y - Xb||^2 + c``.

    skglm's quadratic datafit divides by the number of rows, so the factors are
    rescaled by ``sqrt(k / n)`` to preserve the original ``1 / (2n)`` scaling.
    """
    q, r = np.linalg.qr(x, mode="reduced")
    scale = np.sqrt(r.shape[0] / x.shape[0])
    return scale * r, scale * (q.T @ y)


def _check_standardized(x: np.ndarray) -> None:
    """Reject inputs that would void the unit-step-size SCAD assumption."""
    if x.shape[1] == 0:
        raise ValueError("SCAD requires at least one predictor.")
    if not np.allclose(x.mean(axis=0), 0.0, atol=1e-8):
        raise ValueError("SCAD inputs must be centered on the fitting rows.")
    if not np.allclose(x.var(axis=0), 1.0, atol=1e-6):
        raise ValueError("SCAD inputs must have unit variance on the fitting rows.")
