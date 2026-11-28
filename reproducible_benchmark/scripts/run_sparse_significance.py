"""Paired significance and year-cluster intervals: L0/SCAD vs HGB and Ridge.

For every experiment x date x protocol, each sparse model is compared with HGB
(the paper's main model) and Ridge (dense linear reference) on identical outer
folds and OOF rows:

* per-fold R2: paired t-test and Wilcoxon (same tests as the existing appendix);
* pooled R2/RMSE/MAE deltas with 95% test-year cluster bootstrap intervals;
* Holm adjustment across all comparisons, reported beside the raw p-values.

Deltas are sparse minus reference: positive R2 (negative RMSE) favors the
sparse model. Usage::

    python -m reproducible_benchmark.scripts.run_sparse_significance
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, wilcoxon
from tqdm import tqdm

from reproducible_benchmark.config import TABLE_DIR
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.sparse_linear_benchmark import SPARSE_TABLE_DIR
from reproducible_benchmark.uncertainty import _derived_seed, paired_model_difference

CHALLENGERS = ("l0", "scad")
REFERENCES = ("hgb", "ridge")
BROAD_POOL = "Broad pool"
KEYS = ["experiment", "date_label", "protocol"]
OOF_COLUMNS = ["FIPS", "year", "observed", "predicted", "model", "protocol"]
DTYPES = {"fold": str, "FIPS": str}


def load(kind: str) -> pd.DataFrame:
    """Return legacy + sparse ``per_fold`` or ``oof`` rows for both experiments."""
    legacy = {
        ("per_fold", "leadtime"): "leadtime_per_fold.csv",
        ("per_fold", "model_comparison"): "model_comparison_per_fold_clean.csv",
        ("oof", "leadtime"): "leadtime_oof_predictions.csv",
        ("oof", "model_comparison"): "model_comparison_oof_predictions.csv",
    }
    wanted = (
        ["model", "protocol", "fold", "r2", "date_label", "variant"]
        if kind == "per_fold"
        else OOF_COLUMNS + ["date_label", "variant"]
    )
    frames = []
    for experiment in ("leadtime", "model_comparison"):
        for path in (TABLE_DIR / legacy[kind, experiment], SPARSE_TABLE_DIR / f"sparse_linear_{experiment}_{kind}.csv"):
            frame = pd.read_csv(path, dtype=DTYPES, usecols=lambda c: c in wanted)
            if "variant" in frame:  # lead time also has HGB no_nass; keep crop-report rows
                frame = frame[frame["variant"].isin(["with_nass", "with_crop_reports"])]
            if experiment == "model_comparison":
                frame = frame.assign(date_label=BROAD_POOL)
            frames.append(frame.assign(experiment=experiment).drop(columns="variant", errors="ignore"))
    data = pd.concat(frames, ignore_index=True)
    return data[data["model"].isin(CHALLENGERS + REFERENCES)]


def compare(key, challenger, reference, folds, oof, n_boot, seed) -> dict:
    ref_folds = folds[folds["model"] == reference][["fold", "r2"]]
    new_folds = folds[folds["model"] == challenger][["fold", "r2"]]
    paired = ref_folds.merge(new_folds, on="fold", suffixes=("_ref", "_new"), validate="one_to_one")
    if not len(paired) == len(ref_folds) == len(new_folds):
        raise ValueError(f"Fold mismatch for {key} {challenger} vs {reference}")
    delta = paired["r2_new"] - paired["r2_ref"]
    row = dict(zip(KEYS, key), challenger=challenger, reference=reference, n_folds=len(paired))
    row["mean_fold_delta_r2"] = float(delta.mean())
    row["median_fold_delta_r2"] = float(delta.median())
    row["challenger_wins"] = int((delta > 0).sum())
    row["paired_t_p"] = float(ttest_rel(paired["r2_new"], paired["r2_ref"]).pvalue)
    row["wilcoxon_p"] = float(wilcoxon(paired["r2_new"], paired["r2_ref"]).pvalue)
    effective_seed = _derived_seed(seed, (*key, challenger, reference))
    row.update(
        paired_model_difference(
            oof[oof["model"] == reference],
            oof[oof["model"] == challenger],
            n_boot=n_boot,
            seed=effective_seed,
        )
    )
    return row


def holm(p_values: pd.Series) -> np.ndarray:
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = p_values.to_numpy(dtype=float)
    order = np.argsort(p)
    scaled = (len(p) - np.arange(len(p))) * p[order]
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(np.maximum.accumulate(scaled), 1.0)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    folds, oof = load("per_fold"), load("oof")
    fold_groups = dict(tuple(folds.groupby(KEYS)))
    tasks = [
        (key, challenger, reference, fold_groups[key], group)
        for key, group in oof.groupby(KEYS)
        for challenger in CHALLENGERS
        for reference in REFERENCES
    ]
    jobs = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
        delayed(compare)(*task, args.n_boot, args.seed) for task in tasks
    )
    rows = list(tqdm(jobs, total=len(tasks), desc="Sparse significance", unit="comparison"))

    results = pd.DataFrame(rows)
    for test in ("paired_t_p", "wilcoxon_p"):
        results[test.replace("_p", "_p_holm")] = holm(results[test])
    results["n_comparisons"] = len(results)
    results["n_boot"], results["seed"] = args.n_boot, args.seed
    date_order = {label: i for i, label in enumerate([d.label for d in FORECAST_DATES] + [BROAD_POOL])}
    results = results.sort_values(
        ["reference", "challenger", "experiment", "date_label", "protocol"],
        key=lambda col: col.map(date_order) if col.name == "date_label" else col,
    )
    path = SPARSE_TABLE_DIR / "sparse_linear_significance.csv"
    results.to_csv(path, index=False)
    print(f"Wrote {path} ({len(results)} comparisons)")
    view = ["reference", "challenger", "date_label", "protocol", "pooled_delta_r2",
            "pooled_delta_r2_ci_low", "pooled_delta_r2_ci_high", "paired_t_p_holm", "wilcoxon_p_holm"]
    print(results[view].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
