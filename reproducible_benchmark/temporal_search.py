"""Nested, training-only hyperparameter search for GRU/TCN (V3 Workstream B).

Inside one outer fold (the outer test rows are never touched until the end):

1. Inner splits come from ``inner_cv.inner_splits``, the same protocol-aware
   splits used by L0/SCAD. Imputation, scaling and the optional missingness
   indicators are fitted on each inner-fit set only.
2. Random search: ``n_trials`` configurations, the first being the legacy
   fixed configuration as a reference point. The candidate list depends only
   on (model, date), so every outer fold evaluates the same candidates and only
   the selection differs. Each configuration trains on every
   inner split with early stopping, and its validation-MSE curve is recorded per
   epoch.
3. Curves are pooled across splits (weighted by validation rows). A split that
   stopped early is padded with its last value. The configuration score is the
   minimum of the pooled curve, and its argmin is the epoch budget.
4. The ``n_finalists`` best configurations are re-trained with extra seeds. The
   winner is chosen by its seed-averaged pooled curve, not by a lucky seed.
5. The winner is refitted on all outer-training rows for the chosen number of
   epochs (no validation rows held back, same learning-rate schedule), once per
   final seed, and predicts the outer test rows.

Everything (configs, curves, chosen epochs, timings) is returned for logging.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import TARGET
from .inner_cv import inner_splits
from .temporal_cv import _standardize
from .temporal_data import TemporalSplit, to_tensors
from .temporal_tuned_models import NeuralConfig, build_tuned_model, tcn_receptive_field

PREDICT_CHUNK = 8192


@dataclass(frozen=True)
class SearchBudget:
    n_trials: int = 32
    n_finalists: int = 3
    finalist_seeds: int = 2  # extra seeds per finalist
    n_seeds: int = 5  # final refits on the outer-training fold


@dataclass(frozen=True)
class Arrays:
    temporal: np.ndarray
    static: np.ndarray
    y: np.ndarray  # bu/acre


@dataclass(frozen=True)
class Prepared:
    fit: Arrays
    evaluate: Arrays
    y_mean: float
    y_std: float


def legacy_config(model: str) -> NeuralConfig:
    """The V2 fixed settings expressed in the new search space."""
    return NeuralConfig(
        model=model, hidden=64 if model == "gru" else 32, layers=1 if model == "gru" else 3,
        kernel=3, dropout=0.1, static_hidden=32, head_hidden=32, learning_rate=1e-3,
        weight_decay=1e-4, batch_size=256, lr_decay=1.0, grad_clip=0.0,
        static_missing_indicators=False,
    )


def sample_configs(model: str, n_trials: int, n_steps: int, seed: int) -> list[NeuralConfig]:
    """Legacy reference first, then random draws from the conditional space."""
    rng = np.random.default_rng(seed)
    tcn_shapes = [(k, n) for k in (2, 3) for n in (1, 2, 3) if tcn_receptive_field(k, n) >= n_steps]
    configs = [legacy_config(model)]
    while len(configs) < n_trials:
        if model == "gru":
            hidden, layers, kernel = int(rng.choice([32, 64, 128])), int(rng.choice([1, 2])), 3
        else:
            kernel, layers = tcn_shapes[rng.integers(len(tcn_shapes))]
            hidden = int(rng.choice([16, 32, 64]))
        optimizer = str(rng.choice(["adam", "adamw"]))
        # Adam adds the decay to the gradient (L2); AdamW decays weights directly by
        # lr * wd per step, so it needs a larger range to have any effect.
        decay_range = (-4, -1) if optimizer == "adamw" else (-6, -3)
        configs.append(
            NeuralConfig(
                model=model, hidden=hidden, layers=int(layers), kernel=int(kernel),
                dropout=float(rng.uniform(0.0, 0.3)),
                static_hidden=int(rng.choice([32, 64, 128])),
                head_hidden=int(rng.choice([32, 64, 128])),
                learning_rate=float(10 ** rng.uniform(np.log10(3e-4), np.log10(3e-3))),
                weight_decay=float(10 ** rng.uniform(*decay_range)),
                batch_size=int(rng.choice([256, 512, 1024])),
                # Halving every ~34 (0.98) or ~14 (0.95) epochs matches observed training lengths.
                lr_decay=float(rng.choice([1.0, 0.98, 0.95])),
                grad_clip=float(rng.choice([0.0, 1.0])),
                static_missing_indicators=bool(rng.integers(2)),
                optimizer=optimizer,
                loss=str(rng.choice(["mse", "huber"])),
            )
        )
    return configs


def prepare(fit_rows: pd.DataFrame, eval_rows: pd.DataFrame, split: TemporalSplit,
            indicators: bool, target: str = TARGET) -> Prepared:
    """Impute, add indicators, and standardize using ``fit_rows`` statistics only."""
    t_fit, s_fit, t_means, s_means = to_tensors(fit_rows, split)
    t_eval, s_eval, _, _ = to_tensors(eval_rows, split, temporal_means=t_means, static_means=s_means)
    if indicators:
        columns = [c for c in split.static_features if fit_rows[c].isna().any()]
        s_fit = np.hstack([s_fit, fit_rows[columns].isna().to_numpy(np.float32)])
        s_eval = np.hstack([s_eval, eval_rows[columns].isna().to_numpy(np.float32)])
    t_mean, t_std = _standardize(t_fit, 0, 1)
    s_mean, s_std = _standardize(s_fit, 0)
    y_fit = fit_rows[target].to_numpy(np.float32)
    return Prepared(
        fit=Arrays(((t_fit - t_mean) / t_std).astype(np.float32), ((s_fit - s_mean) / s_std).astype(np.float32), y_fit),
        evaluate=Arrays(((t_eval - t_mean) / t_std).astype(np.float32), ((s_eval - s_mean) / s_std).astype(np.float32),
                        eval_rows[target].to_numpy(np.float32)),
        y_mean=float(y_fit.mean()),
        y_std=float(y_fit.std() or 1.0),
    )


def predict(model: nn.Module, arrays: Arrays, prepared: Prepared) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        out = [
            model(torch.from_numpy(arrays.temporal[i : i + PREDICT_CHUNK]),
                  torch.from_numpy(arrays.static[i : i + PREDICT_CHUNK])).numpy()
            for i in range(0, len(arrays.y), PREDICT_CHUNK)
        ]
    return np.concatenate(out).astype(float) * prepared.y_std + prepared.y_mean


def train(cfg: NeuralConfig, prepared: Prepared, seed: int, epochs: int | None = None,
          validate: bool = True) -> tuple[nn.Module, dict]:
    """Train on ``prepared.fit``. With ``validate``, early-stop on ``prepared.evaluate``.

    Without validation, train exactly ``epochs`` epochs (final refit). The
    learning-rate decay is per epoch, so a refit follows the same learning-rate
    trajectory the inner runs saw. A non-finite loss (divergence) ends the run;
    its validation MSE is recorded as ``inf`` so it can never be selected.
    """
    fit = prepared.fit
    model = build_tuned_model(cfg, fit.temporal.shape[2], fit.static.shape[1], seed)
    optimizer_class = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    loss_fn = nn.functional.huber_loss if cfg.loss == "huber" else nn.functional.mse_loss
    scheduler = (torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.lr_decay)
                 if cfg.lr_decay < 1.0 else None)
    generator = torch.Generator().manual_seed(seed)
    temporal, static = torch.from_numpy(fit.temporal), torch.from_numpy(fit.static)
    y = torch.from_numpy((fit.y - prepared.y_mean) / prepared.y_std)
    history: dict = {"train_loss": [], "val_mse": [], "best_epoch": 0, "diverged": False}
    best = np.inf
    for epoch in range(1, (epochs or cfg.max_epochs) + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(y), generator=generator).split(cfg.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(model(temporal[idx], static[idx]), y[idx])
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            total += loss.item() * len(idx)
        # Training objective on the standardized target (MSE or Huber); validation is MSE in bu/acre^2.
        history["train_loss"].append(total / len(y))
        if not np.isfinite(total):
            history["diverged"] = True
            if validate:
                history["val_mse"].append(np.inf)
            break
        if scheduler is not None:
            scheduler.step()
        if not validate:
            continue
        val_mse = float(np.mean((predict(model, prepared.evaluate, prepared) - prepared.evaluate.y) ** 2))
        if not np.isfinite(val_mse):
            val_mse = np.inf
        history["val_mse"].append(val_mse)
        if val_mse < best * (1 - 1e-4):
            best, history["best_epoch"] = val_mse, epoch
        elif epoch - history["best_epoch"] >= cfg.patience:
            break
    return model, history


def pooled_curve(curves: list[list[float]], weights: list[int]) -> np.ndarray:
    """Row-weighted mean validation MSE per epoch; short curves keep their last value."""
    length = max(len(c) for c in curves)
    padded = np.array([c + [c[-1]] * (length - len(c)) for c in curves])
    return (padded * np.array(weights)[:, None]).sum(axis=0) / sum(weights)


def tune_and_predict(train_rows: pd.DataFrame, test_rows: pd.DataFrame, split: TemporalSplit,
                     model: str, protocol: str, budget: SearchBudget, seed: int, *,
                     config_seed: int, target: str = TARGET) -> dict:
    """Run the full nested search for one outer fold; return predictions and logs.

    ``config_seed`` fixes the candidate configurations (use one per model and
    date, so every outer fold evaluates the same candidates); ``seed`` drives
    weight initialization and batch order for this fold.
    """
    started = time.time()
    torch.set_num_threads(1)
    folds = inner_splits(train_rows, protocol, target)
    inner = {flag: [prepare(a, b, split, flag, target) for a, b in folds] for flag in (False, True)}
    weights = [len(b) for _, b in folds]

    def evaluate(cfg: NeuralConfig, seeds: list[int], runs: list | None = None) -> dict:
        runs = list(runs or []) + [
            [train(cfg, p, seed + s)[1] for p in inner[cfg.static_missing_indicators]] for s in seeds
        ]
        # Pool every (seed, split) curve: equals the seed-average of per-seed pooled curves.
        curve = pooled_curve([h["val_mse"] for run in runs for h in run], weights * len(runs))
        return {"config": cfg.as_dict(), "n_seeds": len(runs), "score_mse": float(curve.min()),
                "best_epoch": int(curve.argmin()) + 1, "pooled_curve": curve.tolist(), "runs": runs}

    configs = sample_configs(model, budget.n_trials, split.max_month, config_seed)
    trials = [evaluate(cfg, [0]) for cfg in configs]
    ranked = sorted(range(len(trials)), key=lambda i: trials[i]["score_mse"])[: budget.n_finalists]
    extra = list(range(1, budget.finalist_seeds + 1))
    finalists = [evaluate(configs[i], extra, trials[i]["runs"]) | {"trial": i} for i in ranked]
    winner = min(finalists, key=lambda f: f["score_mse"])
    if not np.isfinite(winner["score_mse"]):
        raise RuntimeError("Every configuration diverged on the inner splits.")
    cfg = configs[winner["trial"]]

    outer = prepare(train_rows, test_rows, split, cfg.static_missing_indicators, target)
    predictions, final_curves = [], []
    for s in range(budget.n_seeds):
        fitted, history = train(cfg, outer, seed + 1000 + s, epochs=winner["best_epoch"], validate=False)
        if history["diverged"]:
            raise RuntimeError(f"Final refit diverged (seed index {s}).")
        predictions.append(predict(fitted, outer.evaluate, outer))
        final_curves.append(history["train_loss"])
    return {
        "y_test": outer.evaluate.y.astype(float),
        "predictions": np.array(predictions),
        "config": cfg.as_dict(),
        "config_trial": winner["trial"],  # index into the shared candidate list (0 = legacy V2)
        "config_seed": config_seed,
        "epochs": winner["best_epoch"],
        "inner_score_rmse": float(np.sqrt(winner["score_mse"])),
        "trials": trials,
        "finalists": finalists,
        "final_train_curves": final_curves,
        "n_inner_splits": len(folds),
        "seconds": time.time() - started,
    }
