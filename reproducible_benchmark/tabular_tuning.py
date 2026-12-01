"""Nested, training-only tuning of the tabular models (plan Section 15).

Inside one outer fold:

1. **Screening.** The paper's RF+TreeSHAP ranking (``rank_features``) is
   computed on the outer-training rows and, separately, on every inner-fit set.
   Depth ``k`` keeps the top ``k`` features. ``k`` >= pool size keeps the whole
   pool in its original order, i.e. no supervised screening.
2. **Search.** Each candidate pipeline (depth + hyperparameters) is scored by
   pooled inner-validation MSE on the protocol's inner splits (``inner_cv``):

   * Ridge / L0 / SCAD: exhaustive grid of depth x model grid.
   * HGB / RF: 32 random configurations, depth included. Trial 0 is the V2
     hyperparameter set at the paper's depth (81). The top 3 are re-scored with
     2 extra seeds. HGB boosting rounds are the argmin of the pooled inner
     validation curve, like the neural epoch budget.
3. **Refit.** The winner is refitted on the outer-training rows (5 seeds for
   HGB/RF, which are stochastic) and predicts the outer test rows: pipeline
   ``tuned``. The screening controls force depth 81 (``k81``) or the whole pool
   (``all``). For grid models that is the best grid point at that depth; for
   HGB/RF it is the winning configuration at that depth, with HGB rounds
   re-chosen on the inner curve.

The outer test rows are used only for the final predictions.
"""

from __future__ import annotations

import os
import pickle
import time
import traceback
import warnings
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

from .config import TARGET
from .cv import _prediction_metadata
from .feature_selection import (
    SelectionConfig,
    clean_candidate_features,
    end_of_season_candidate_features,
    rank_features,
)
from .features import FORECAST_DATES, leadtime_features
from .inner_cv import inner_splits
from .nested_common import BASE_SEED, benchmark_data, outer_split, pooled_curve, provenance
from .preprocessing import prepare_xy
from .sparse_linear import _GridPredictions, build_search, prepare_arrays, score_grid
from .uncertainty import _derived_seed

TABULAR_MODELS = ("hgb", "rf", "scad", "l0", "ridge")  # slowest first
GRID_MODELS = ("ridge", "l0", "scad")
DEPTHS = (20, 40, 60, 81, 120, None)  # None = the whole pool (no screening)
PAPER_DEPTH = 81
BROAD_POOL = "Broad pool"
PIPELINES = ("tuned", "k81", "all")
V2 = {  # models.build_model settings; HGB rounds are tuned instead of sklearn's internal early stopping
    "hgb": {"learning_rate": 0.05, "max_leaf_nodes": 31, "max_depth": 8, "min_samples_leaf": 20,
            "l2_regularization": 0.0, "max_features": 1.0, "loss": "squared_error"},
    "rf": {"n_estimators": 100, "max_depth": 15, "min_samples_leaf": 10, "max_features": 1.0, "max_samples": 1.0},
}
RIDGE_ALPHAS = tuple(10.0 ** (np.arange(50) * 7 / 49 - 3))  # 1e-3..1e4; index 21 is exactly the V2 alpha 1.0


@dataclass(frozen=True)
class TabularBudget:
    n_trials: int = 32
    n_finalists: int = 3
    finalist_seeds: int = 2
    final_seeds: int = 5
    rf_trees: int = 300
    rf_search_trees: int = 150  # pre-declared fallback (plan 15.6), adopted from local timings
    hgb_max_rounds: int = 5000  # lr 0.01 needs ~2400 rounds on full folds; 2000 would bind
    hgb_chunk: int = 50
    hgb_patience: int = 200


@dataclass(frozen=True)
class Screen:
    """Fold-local RF+TreeSHAP rankings of one candidate pool."""

    pool: list[str]
    outer_ranking: list[str]
    splits: list[tuple[pd.DataFrame, pd.DataFrame]]
    inner_rankings: list[list[str]]

    def depths(self) -> list[int]:
        return sorted({min(k or len(self.pool), len(self.pool)) for k in DEPTHS})

    @property
    def paper_depth(self) -> int:
        return min(PAPER_DEPTH, len(self.pool))

    def features(self, k: int, split: int | None = None) -> list[str]:
        """Top ``k`` of the outer ranking (``split=None``) or of one inner ranking."""
        if k >= len(self.pool):
            return list(self.pool)
        return (self.outer_ranking if split is None else self.inner_rankings[split])[:k]


def build_screen(train: pd.DataFrame, candidates: list[str], protocol: str, target: str = TARGET) -> Screen:
    pool = clean_candidate_features(train, candidates)
    splits = inner_splits(train, protocol, target)

    def rank(rows: pd.DataFrame) -> list[str]:
        return rank_features(rows, pool, target, SelectionConfig(), n_jobs=1)["feature"].tolist()

    return Screen(pool, rank(train), splits, [rank(fit) for fit, _ in splits])


# --- Ridge / L0 / SCAD: exhaustive grid over depth x model grid ------------------------------

class RidgeSearch:
    """Closed-form ridge path on predictors standardized on the fitting rows."""

    method = "inner_cv_ridge_svd_v1"

    def grid(self, outer, splits) -> list[dict]:
        return [{"alpha": float(alpha)} for alpha in RIDGE_ALPHAS]

    def predict_grid(self, arrays, grid: list[dict]) -> _GridPredictions:
        y_mean = arrays.y_fit.mean()
        u, s, vt = np.linalg.svd(arrays.x_fit, full_matrices=False)
        alphas = np.array([point["alpha"] for point in grid])
        shrink = s[:, None] / (s[:, None] ** 2 + alphas[None, :])
        coefs = vt.T @ (shrink * (u.T @ (arrays.y_fit - y_mean))[:, None])
        return _GridPredictions(arrays.x_eval @ coefs + y_mean, (coefs != 0).sum(axis=0), 0)

    @staticmethod
    def boundary(params: dict, grid: list[dict]) -> list[str]:
        return [f"alpha_{side}" for side, point in (("min", grid[0]), ("max", grid[-1]))
                if params["alpha"] == point["alpha"]]


def tune_grid_model(model: str, screen: Screen, train: pd.DataFrame, test: pd.DataFrame,
                    target: str = TARGET) -> dict:
    search = RidgeSearch() if model == "ridge" else build_search(model)
    by_depth = {}
    for k in screen.depths():
        outer = prepare_arrays(train, test, screen.features(k), target, model)
        splits = [prepare_arrays(fit, val, screen.features(k, i), target, model)
                  for i, (fit, val) in enumerate(screen.splits)]
        grid, inner_mse, final = score_grid(search, outer, splits)
        best = int(np.argmin(inner_mse))
        by_depth[k] = {"k": k, "params": grid[best], "inner_mse": float(inner_mse[best]),
                       "boundary": search.boundary(grid[best], grid), "grid_size": len(grid),
                       "n_nonzero": int(final.n_nonzero[best]), "nonconverged": int(final.nonconverged),
                       "predictions": [final.predictions[:, best]]}
    winner = min(by_depth.values(), key=lambda d: d["inner_mse"])
    pipelines = {"tuned": winner, "k81": by_depth[screen.paper_depth], "all": by_depth[len(screen.pool)]}
    depth_log = [{key: value for key, value in d.items() if key != "predictions"} for d in by_depth.values()]
    return {"method": search.method, "pipelines": pipelines, "depth_log": depth_log}


# --- HGB / RF: random search over depth + hyperparameters ------------------------------------

def _log_uniform(rng, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _choice(rng, options: tuple):
    return options[int(rng.integers(len(options)))]


def sample_configs(model: str, screen: Screen, n: int, rng) -> list[dict]:
    """Trial 0 = V2 at the paper's depth; then ``n - 1`` random configurations."""
    configs = [{**V2[model], "k": screen.paper_depth}]
    depths = tuple(screen.depths())
    while len(configs) < n:
        if model == "hgb":
            cfg = {"learning_rate": _log_uniform(rng, 0.01, 0.3),
                   "max_leaf_nodes": _choice(rng, (15, 31, 63, 127, 255)),
                   "max_depth": _choice(rng, (None, 4, 6, 8, 12)),
                   "min_samples_leaf": int(round(_log_uniform(rng, 5, 200))),
                   "l2_regularization": _log_uniform(rng, 1e-6, 10.0),
                   "max_features": float(rng.uniform(0.3, 1.0)),
                   "loss": _choice(rng, ("squared_error", "absolute_error"))}
        else:  # n_estimators None = the budget's tree count (more trees never hurt, so not tuned)
            cfg = {"n_estimators": None, "max_depth": _choice(rng, (None, 10, 15, 20, 30)),
                   "min_samples_leaf": int(round(_log_uniform(rng, 1, 50))),
                   "max_features": _choice(rng, (0.2, 0.33, 0.5, 0.7, 1.0)),
                   "max_samples": _choice(rng, (0.5, 0.7, 1.0))}
        configs.append({**cfg, "k": int(_choice(rng, depths))})
    return configs


def _estimator(model: str, cfg: dict, seed: int, budget: TabularBudget, rounds: int | None = None,
               search: bool = False):
    if model == "hgb":
        params = {key: value for key, value in cfg.items() if key != "k"}
        return HistGradientBoostingRegressor(**params, max_iter=rounds, early_stopping=False, random_state=seed)
    trees = cfg["n_estimators"] or (budget.rf_search_trees if search else budget.rf_trees)
    return RandomForestRegressor(n_estimators=trees, max_depth=cfg["max_depth"],
                                 min_samples_leaf=cfg["min_samples_leaf"], max_features=cfg["max_features"],
                                 max_samples=None if cfg["max_samples"] >= 1 else cfg["max_samples"],
                                 n_jobs=1, random_state=seed)


def _validation_curve(model: str, cfg: dict, seed: int, arrays, budget: TabularBudget) -> list[float]:
    """Validation MSE per boosting round (HGB, patience-stopped), or one value (RF)."""
    x_fit, y_fit, x_val, y_val = arrays
    if model == "rf":
        predicted = _estimator(model, cfg, seed, budget, search=True).fit(x_fit, y_fit).predict(x_val)
        return [float(np.mean((predicted - y_val) ** 2))]
    estimator = _estimator(model, cfg, seed, budget, rounds=budget.hgb_chunk).set_params(warm_start=True)
    best, best_round, rounds = np.inf, 0, 0
    while rounds < budget.hgb_max_rounds:
        rounds += budget.hgb_chunk
        estimator.set_params(max_iter=rounds).fit(x_fit, y_fit)
        mse = float(np.mean((estimator.predict(x_val) - y_val) ** 2))
        if mse < best:
            best, best_round = mse, rounds
        elif rounds - best_round >= budget.hgb_patience:
            break
    return [float(np.mean((p - y_val) ** 2)) for p in estimator.staged_predict(x_val)]


def _evaluate(model: str, cfg: dict, seeds: list[int], screen: Screen, target: str, budget: TabularBudget,
              prior: dict | None = None) -> dict:
    """Pooled inner-validation curve over splits x seeds; ``prior`` holds seeds already run."""
    curves = list(prior["curves"]) if prior else []
    weights = list(prior["weights"]) if prior else []
    for i, (fit, val) in enumerate(screen.splits):
        arrays = prepare_xy(fit, val, screen.features(cfg["k"], i), target, model)
        for seed in seeds:
            curves.append(_validation_curve(model, cfg, seed, arrays, budget))
            weights.append(len(arrays[3]))
    curve = pooled_curve(curves, weights)
    return {"config": cfg, "score_mse": float(curve.min()), "n_seeds": (prior["n_seeds"] if prior else 0) + len(seeds),
            "rounds": int(curve.argmin()) + 1 if model == "hgb" else None, "curves": curves, "weights": weights}


def tune_random_model(model: str, screen: Screen, train: pd.DataFrame, test: pd.DataFrame, target: str,
                      budget: TabularBudget, seed: int, config_seed: int) -> dict:
    configs = sample_configs(model, screen, budget.n_trials, np.random.default_rng(config_seed))
    trials = [_evaluate(model, cfg, [seed], screen, target, budget) for cfg in configs]
    ranked = sorted(range(len(trials)), key=lambda i: trials[i]["score_mse"])[: budget.n_finalists]
    extra = [seed + j for j in range(1, budget.finalist_seeds + 1)]
    finalists = [_evaluate(model, configs[i], extra, screen, target, budget, prior=trials[i]) | {"trial": i}
                 for i in ranked]
    winner = min(finalists, key=lambda f: f["score_mse"])
    chosen = {"tuned": winner}
    for name, k in (("k81", screen.paper_depth), ("all", len(screen.pool))):
        chosen[name] = winner if k == winner["config"]["k"] else (
            _evaluate(model, {**winner["config"], "k": k}, [seed], screen, target, budget) | {"trial": None})

    final_seeds = [seed + 1000 + j for j in range(budget.final_seeds)]
    pipelines, refits = {}, {}
    for name, picked in chosen.items():
        if id(picked) not in refits:
            x_train, y_train, x_test, _ = prepare_xy(train, test, screen.features(picked["config"]["k"]),
                                                     target, model)
            refits[id(picked)] = [_estimator(model, picked["config"], s, budget, rounds=picked["rounds"])
                                  .fit(x_train, y_train).predict(x_test) for s in final_seeds]
        pipelines[name] = {"k": picked["config"]["k"],
                           "params": {key: v for key, v in picked["config"].items() if key != "k"},
                           "inner_mse": picked["score_mse"], "rounds": picked["rounds"],
                           "n_seeds_scored": picked["n_seeds"], "trial": picked["trial"],
                           "predictions": refits[id(picked)]}
    return {"method": f"inner_cv_random_search_{model}_v1", "pipelines": pipelines,
            "trial_log": [{"trial": i, "config": t["config"], "score_mse": t["score_mse"], "rounds": t["rounds"]}
                          for i, t in enumerate(trials)],
            "finalist_log": [{"trial": f["trial"], "score_mse": f["score_mse"], "rounds": f["rounds"]}
                             for f in finalists],
            "winner_curve": pooled_curve(winner["curves"], winner["weights"]).tolist()}


# --- Outer-fold worker (importable by joblib workers) ----------------------------------------

def candidates_for(experiment: str, date_label: str) -> list[str]:
    data = benchmark_data()
    if experiment == "model_comparison":
        return end_of_season_candidate_features(data, with_nass=True)
    return leadtime_features(data, next(d for d in FORECAST_DATES if d.label == date_label), with_nass=True)


def run_fold(task: tuple, budget: TabularBudget, path: str) -> str:
    """Run one (model, experiment, date, protocol, fold); on failure write ``<path>.error``."""
    try:
        return _run_fold(task, budget, path)
    except Exception:  # noqa: BLE001 - recorded and reported by the runner
        with open(f"{path}.error", "w") as handle:
            handle.write(traceback.format_exc())
        return f"{path}.error"


def _run_fold(task: tuple, budget: TabularBudget, path: str) -> str:
    model, experiment, date_label, protocol, fold = task
    # All-missing columns in early training years are mean-imputed to 0 by design.
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    started = time.time()
    train, test = outer_split(protocol, fold)
    with threadpool_limits(limits=1):
        screen = build_screen(train, candidates_for(experiment, date_label), protocol)
        if model in GRID_MODELS:
            result = tune_grid_model(model, screen, train, test)
        else:
            result = tune_random_model(model, screen, train, test, TARGET, budget,
                                       seed=_derived_seed(BASE_SEED, task),
                                       config_seed=_derived_seed(BASE_SEED, (model, experiment, date_label)))
    result |= {
        "task": task,
        "budget": asdict(budget),
        "pool_size": len(screen.pool),
        "depths": screen.depths(),
        "outer_ranking": screen.outer_ranking,
        "n_inner_splits": len(screen.splits),
        "test": test[["FIPS", "year", "state_fips", TARGET]].reset_index(drop=True),
        "y_test": test[TARGET].to_numpy(dtype=float),
        "metadata": _prediction_metadata(train, test, n_candidates=len(screen.pool),
                                         n_selected=len(screen.pool), metadata={}),
        "seconds": time.time() - started,
        **provenance(("numpy", "pandas", "scikit-learn", "shap", "skglm")),
    }
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(result, handle)
    os.replace(tmp, path)
    return path
