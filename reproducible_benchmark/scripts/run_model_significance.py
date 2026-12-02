"""Pre-specified significance families for the V3 model comparison (plan Section 15.5).

Every comparison is challenger minus reference on identical outer folds and OOF
rows, per experiment x date x protocol:

* per-fold R2 (averaged over training seeds): paired t-test and Wilcoxon;
* pooled R2/RMSE/MAE deltas with 95% test-year cluster bootstrap intervals,
  averaged over seed pairs;
* Holm adjustment within each family, beside the raw p-values.

Families run only when all their prediction sets exist, so the same script
serves the interim check now and the final analysis after Workstream C::

    python -m reproducible_benchmark.scripts.run_model_significance
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import r2_score
from tqdm import tqdm

from reproducible_benchmark.config import TABLE_DIR
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.scripts.run_sparse_significance import BROAD_POOL, holm
from reproducible_benchmark.uncertainty import _derived_seed, seed_mean_paired_difference

KEYS = ["experiment", "date_label", "protocol"]
COLUMNS = KEYS + ["fold", "FIPS", "year", "observed", "predicted", "seed", "name"]
TABULAR = ("ridge", "l0", "scad", "rf", "hgb")
NEURAL = ("gru", "tcn")


def families() -> dict[str, list[tuple[str, str]]]:
    """(challenger, reference) name pairs. ``_v2`` = the earlier fixed / RF-81 runs."""
    return {
        "primary": [(f"{m}_tuned", "hgb_tuned") for m in ("ridge", "l0", "scad", "rf", *NEURAL)],
        "tuned_vs_v2": [(f"{m}_tuned", f"{m}_v2") for m in (*TABULAR, *NEURAL)],
        "screening": [(f"{m}_{p}", f"{m}_k81") for m in TABULAR for p in ("all", "tuned")],
        "neural_ensemble": [(f"{m}_ensemble", "hgb_tuned") for m in NEURAL],
        "interim_neural_vs_fixed": [(f"{m}_tuned", ref) for m in NEURAL for ref in ("hgb_v2", "ridge_v2")],
    }


NEEDED = {*COLUMNS, "model", "pipeline", "variant"}  # OOF files have ~40 columns; load only these (memory)


def _read(path, rename: dict | None = None, **assign) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"fold": str, "FIPS": str, "seed": str}, low_memory=False,
                        usecols=lambda column: column in NEEDED)
    frame = frame.rename(columns=rename or {}).assign(**assign)
    if "date_label" not in frame or frame["experiment"].eq("model_comparison").all():
        frame["date_label"] = BROAD_POOL
    if "variant" in frame:
        frame = frame[frame["variant"].isin(["with_nass", "with_crop_reports"])]
    if "seed" not in frame:
        frame["seed"] = "0"
    return frame


def load_predictions(tabular_tag: str, hgb_tag: str | None = None) -> pd.DataFrame:
    """All available prediction sets, labelled ``<model>_<version>``.

    ``hgb_tag``: a HGB-only rerun (larger round cap) that replaces the HGB rows of ``tabular_tag``.
    """
    sparse = TABLE_DIR / "sparse_linear"
    tuned = TABLE_DIR / "tabular_tuned" / tabular_tag / "tabular_tuned_oof.csv"
    frames = [
        _read(TABLE_DIR / "leadtime_oof_predictions.csv", experiment="leadtime"),
        _read(TABLE_DIR / "model_comparison_oof_predictions.csv", experiment="model_comparison"),
        _read(sparse / "sparse_linear_leadtime_oof.csv", experiment="leadtime"),
        _read(sparse / "sparse_linear_model_comparison_oof.csv", experiment="model_comparison"),
        _read(TABLE_DIR / "temporal_pilot_oof.csv", experiment="leadtime"),
    ]
    for frame in frames:
        frame["name"] = frame["model"] + "_v2"
    neural = _read(TABLE_DIR / "neural_tuned" / "final" / "neural_tuned_oof.csv", experiment="leadtime")
    neural["name"] = neural["model"] + np.where(neural["seed"] == "ensemble", "_ensemble", "_tuned")
    frames.append(neural)
    if tuned.exists():
        tabular = _read(tuned)
        if hgb_tag:
            rerun = _read(TABLE_DIR / "tabular_tuned" / hgb_tag / "tabular_tuned_oof.csv")
            tabular = pd.concat([tabular[tabular["model"] != "hgb"], rerun[rerun["model"] == "hgb"]], ignore_index=True)
        tabular["name"] = tabular["model"] + "_" + tabular["pipeline"]
        frames.append(tabular)
    else:
        print(f"No Workstream C predictions yet ({tuned}); families that need them are skipped.")
    data = pd.concat([f[COLUMNS] for f in frames], ignore_index=True)
    # Sparse files also hold a Ridge reproduction; keep the archived legacy Ridge only.
    data = data.drop_duplicates(subset=["name", *KEYS, "seed", "FIPS", "year"], keep="first")
    return data


def fold_r2(runs: pd.DataFrame) -> pd.Series:
    """Per-fold R2, averaged over training seeds."""
    by_seed = runs.groupby(["fold", "seed"]).apply(lambda g: r2_score(g["observed"], g["predicted"]))
    return by_seed.groupby(level="fold").mean()


def compare(key: tuple, challenger: str, reference: str, new: pd.DataFrame, ref: pd.DataFrame,
            n_boot: int, seed: int) -> dict:
    paired = pd.concat([fold_r2(new).rename("new"), fold_r2(ref).rename("ref")], axis=1)
    if paired.isna().any().any():
        raise ValueError(f"Fold mismatch for {key} {challenger} vs {reference}")
    delta = paired["new"] - paired["ref"]
    tied = bool(np.allclose(delta, 0))  # e.g. tuned k == 81 in every fold: identical predictions
    row = dict(zip(KEYS, key), challenger=challenger, reference=reference, n_folds=len(paired),
               mean_fold_delta_r2=float(delta.mean()), median_fold_delta_r2=float(delta.median()),
               challenger_wins=int((delta > 0).sum()),
               paired_t_p=1.0 if tied else float(ttest_rel(paired["new"], paired["ref"]).pvalue),
               wilcoxon_p=1.0 if tied else float(wilcoxon(paired["new"], paired["ref"]).pvalue))
    row.update(seed_mean_paired_difference(
        [g for _, g in ref.groupby("seed")], [g for _, g in new.groupby("seed")],
        n_boot=n_boot, seed=_derived_seed(seed, (*key, challenger, reference))))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tabular-tag", default="final", help="Workstream C output folder")
    parser.add_argument("--hgb-tag", default=None, help="HGB-only rerun folder that replaces the HGB predictions")
    parser.add_argument("--output", default="model_significance_v3.csv", help="file name in outputs/tables")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    data = load_predictions(args.tabular_tag, args.hgb_tag)
    groups = {key: dict(tuple(g.groupby("name"))) for key, g in data.groupby(KEYS)}
    tasks = []
    for family, pairs in families().items():
        family_tasks = [(family, key, c, r) for c, r in pairs for key, g in groups.items() if c in g and r in g]
        needed = {name for pair in pairs for name in pair}
        if not needed <= set(data["name"]):
            print(f"Skipping family '{family}': missing {sorted(needed - set(data['name']))}")
            continue
        tasks += family_tasks
    jobs = Parallel(n_jobs=args.n_jobs, return_as="generator")(
        delayed(compare)(key, c, r, groups[key][c], groups[key][r], args.n_boot, args.seed)
        for _, key, c, r in tasks)
    rows = [{"family": family, **row} for (family, *_), row in
            zip(tasks, tqdm(jobs, total=len(tasks), desc="Significance", unit="comparison"))]

    results = pd.DataFrame(rows)
    for family, idx in results.groupby("family").groups.items():
        for test in ("paired_t_p", "wilcoxon_p"):
            results.loc[idx, test.replace("_p", "_p_holm")] = holm(results.loc[idx, test])
        results.loc[idx, "family_size"] = len(idx)
    results["n_boot"], results["seed"] = args.n_boot, args.seed
    order = {label: i for i, label in enumerate([d.label for d in FORECAST_DATES] + [BROAD_POOL])}
    results = results.sort_values(["family", "reference", "challenger", "experiment", "date_label", "protocol"],
                                  key=lambda c: c.map(order) if c.name == "date_label" else c)
    path = TABLE_DIR / args.output
    results.to_csv(path, index=False)
    print(f"Wrote {path}: " + ", ".join(f"{f} {n}" for f, n in results["family"].value_counts().items()))
    view = ["family", "challenger", "reference", "date_label", "protocol", "pooled_delta_r2",
            "pooled_delta_r2_ci_low", "pooled_delta_r2_ci_high", "paired_t_p_holm", "wilcoxon_p_holm"]
    print(results[view].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
