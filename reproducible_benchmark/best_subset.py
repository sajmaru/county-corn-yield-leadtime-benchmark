"""L0-constrained least squares (best-subset regression) on a Gram matrix.

For every support size ``s`` the solver searches for the predictor subset that
maximizes the explained sum of squares ``c_S' G_SS^{-1} c_S``. Here
``G = X'X / n`` and ``c = X'y / n`` are computed from centered predictors and a
centered target. This is equivalent to minimizing the residual sum of squares
subject to ``||beta||_0 <= s``.

Exact best subset is NP-hard, so the solver combines two warm-started paths:

* a forward path, which adds the best predictor and then polishes the support;
* a backward path, which drops the least useful predictor and then polishes it.

After keeping the better support at each size, cross-size refinement reseeds
each size from its improved neighbours: drop one predictor from size ``s + 1``,
or add one to size ``s - 1``. Refinement passes repeat until the path stops
changing.

Polishing is an exhaustive single-swap local search. It repeatedly applies the
best swap (one selected predictor out, one unselected predictor in) until no
swap improves the fit. Every returned support is therefore swap-optimal. That
is a stronger local-optimality condition than coordinate-wise optimality, but
it is not a certificate of global optimality.

Working with the ``p x p`` Gram matrix keeps the cost independent of ``n``.
That suits county-year data, where the number of rows is much larger than the
number of predictors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

JITTER = 1e-10
MAX_REFINEMENT_PASSES = 10
MIN_CONDITIONAL_VARIANCE = 1e-10
RELATIVE_IMPROVEMENT_TOL = 1e-12


@dataclass(frozen=True)
class BestSubsetPath:
    """Supports and least-squares coefficients for sizes ``1..max_size``."""

    supports: tuple[tuple[int, ...], ...]
    coefs: np.ndarray
    explained: np.ndarray
    n_swaps: int

    def coef_for_size(self, size: int) -> np.ndarray:
        """Return the coefficient vector for support size ``size``."""
        return self.coefs[size - 1]


def best_subset_path(
    gram: np.ndarray,
    cov: np.ndarray,
    max_size: int | None = None,
) -> BestSubsetPath:
    """Return the best support found for every size from 1 to ``max_size``.

    Args:
        gram: ``X'X / n`` for centered predictors, shape ``(p, p)``.
        cov: ``X'y / n`` for centered predictors and target, shape ``(p,)``.
        max_size: Largest support size; defaults to ``p``.
    """
    gram = np.asarray(gram, dtype=float)
    cov = np.asarray(cov, dtype=float)
    n_features = cov.shape[0]
    if gram.shape != (n_features, n_features):
        raise ValueError("gram must be a square matrix matching cov")
    max_size = n_features if max_size is None else int(max_size)
    if not 1 <= max_size <= n_features:
        raise ValueError(f"max_size must be in [1, {n_features}], got {max_size}")

    # Scale-aware diagonal jitter keeps exactly collinear subsets solvable
    # without materially changing the least-squares problem.
    gram = gram + JITTER * max(float(np.mean(np.diag(gram))), 1.0) * np.eye(n_features)
    solver = _SwapSolver(gram, cov)
    forward = solver.forward_path(max_size)
    backward = solver.backward_path(max_size)

    best = {
        size: max((forward[size], backward[size]), key=solver.explained)
        for size in range(1, max_size + 1)
    }
    solver.refine_across_sizes(best, max_size)

    supports: list[tuple[int, ...]] = []
    explained = np.empty(max_size)
    coefs = np.zeros((max_size, n_features))
    for size in range(1, max_size + 1):
        support = tuple(sorted(best[size]))
        supports.append(support)
        explained[size - 1] = solver.explained(support)
        coefs[size - 1, list(support)] = solver.coefficients(support)
    return BestSubsetPath(tuple(supports), coefs, explained, solver.n_swaps)


class _SwapSolver:
    """Gram-matrix helpers for greedy paths and single-swap polishing."""

    def __init__(self, gram: np.ndarray, cov: np.ndarray) -> None:
        self.gram = gram
        self.cov = cov
        self.n_features = cov.shape[0]
        self.n_swaps = 0

    def coefficients(self, support) -> np.ndarray:
        idx = list(support)
        return np.linalg.solve(self.gram[np.ix_(idx, idx)], self.cov[idx])

    def explained(self, support) -> float:
        idx = list(support)
        if not idx:
            return 0.0
        return float(self.cov[idx] @ self.coefficients(idx))

    def forward_path(self, max_size: int) -> dict[int, list[int]]:
        path: dict[int, list[int]] = {}
        support: list[int] = []
        for size in range(1, max_size + 1):
            outside = self._outside(support)
            gains = self._addition_gains(support, outside)
            support = support + [outside[int(np.argmax(gains))]]
            support = self.polish(support)
            path[size] = list(support)
        return path

    def backward_path(self, max_size: int) -> dict[int, list[int]]:
        support = list(range(self.n_features))
        path: dict[int, list[int]] = {}
        if max_size == self.n_features:
            path[max_size] = list(support)
        for size in range(self.n_features - 1, 0, -1):
            inverse = np.linalg.inv(self.gram[np.ix_(support, support)])
            beta = inverse @ self.cov[support]
            losses = beta**2 / np.diag(inverse)
            support.pop(int(np.argmin(losses)))
            if size <= max_size:
                support = self.polish(support)
                path[size] = list(support)
        return path

    def refine_across_sizes(self, best: dict[int, list[int]], max_size: int) -> None:
        """Reseed each size from improved neighbours until the path is stable."""
        for _ in range(MAX_REFINEMENT_PASSES):
            changed = False
            for size in range(1, max_size + 1):
                seeds = []
                if size > 1:
                    smaller = best[size - 1]
                    outside = self._outside(smaller)
                    gains = self._addition_gains(smaller, outside)
                    seeds.append(smaller + [outside[int(np.argmax(gains))]])
                if size < max_size:
                    larger = list(best[size + 1])
                    inverse = np.linalg.inv(self.gram[np.ix_(larger, larger)])
                    beta = inverse @ self.cov[larger]
                    larger.pop(int(np.argmin(beta**2 / np.diag(inverse))))
                    seeds.append(larger)
                current = self.explained(best[size])
                for seed in seeds:
                    candidate = self.polish(seed)
                    value = self.explained(candidate)
                    if value > current + RELATIVE_IMPROVEMENT_TOL * max(abs(current), 1.0):
                        best[size], current, changed = candidate, value, True
            if not changed:
                return

    def polish(self, support: list[int]) -> list[int]:
        """Apply best-improvement single swaps until none improves the fit.

        Exact improvements strictly increase the explained sum of squares, so a
        support can never repeat. With (near-)singular Gram matrices, rounding
        noise can still pass the improvement test and cycle among tied supports,
        so a revisited support ends the search.
        """
        support = list(support)
        visited = {frozenset(support)}
        current = self.explained(support)
        while True:
            outside = self._outside(support)
            if not outside:
                return support
            inverse = np.linalg.inv(self.gram[np.ix_(support, support)])
            beta = inverse @ self.cov[support]
            best_value, best_move = current, None
            for position in range(len(support)):
                reduced, reduced_inverse = _drop_from_inverse(support, inverse, position)
                reduced_explained = current - beta[position] ** 2 / inverse[position, position]
                gains = self._addition_gains(reduced, outside, reduced_inverse)
                candidate = int(np.argmax(gains))
                value = reduced_explained + gains[candidate]
                if value > best_value + RELATIVE_IMPROVEMENT_TOL * max(abs(best_value), 1.0):
                    best_value, best_move = value, (position, outside[candidate])
            if best_move is None:
                return support
            position, entering = best_move
            swapped = support[:position] + support[position + 1 :] + [entering]
            if frozenset(swapped) in visited:
                return support
            visited.add(frozenset(swapped))
            support = swapped
            current = self.explained(support)
            self.n_swaps += 1

    def _outside(self, support: list[int]) -> list[int]:
        chosen = set(support)
        return [j for j in range(self.n_features) if j not in chosen]

    def _addition_gains(
        self,
        support: list[int],
        candidates: list[int],
        inverse: np.ndarray | None = None,
    ) -> np.ndarray:
        """Explained-sum-of-squares gain from adding each candidate to ``support``."""
        cand = np.asarray(candidates)
        if not support:
            residual = self.cov[cand]
            variance = np.diag(self.gram)[cand]
        else:
            if inverse is None:
                inverse = np.linalg.inv(self.gram[np.ix_(support, support)])
            cross = self.gram[np.ix_(cand, support)]
            beta = inverse @ self.cov[support]
            residual = self.cov[cand] - cross @ beta
            variance = np.diag(self.gram)[cand] - np.einsum("ij,jk,ik->i", cross, inverse, cross)
        return np.where(
            variance > MIN_CONDITIONAL_VARIANCE,
            residual**2 / np.maximum(variance, MIN_CONDITIONAL_VARIANCE),
            0.0,
        )


def _drop_from_inverse(
    support: list[int],
    inverse: np.ndarray,
    position: int,
) -> tuple[list[int], np.ndarray]:
    """Return the support and inverse Gram block after removing one member."""
    keep = [k for k in range(len(support)) if k != position]
    reduced = [support[k] for k in keep]
    column = inverse[keep, position]
    reduced_inverse = (
        inverse[np.ix_(keep, keep)] - np.outer(column, column) / inverse[position, position]
    )
    return reduced, reduced_inverse
