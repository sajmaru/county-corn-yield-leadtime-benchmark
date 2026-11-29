"""Run the nested GRU/TCN search over dates x protocols x outer folds (resumable).

Each outer fold is one job, cached as a pickle under
``outputs/tables/neural_tuned/<tag>/folds/``. Re-running skips finished folds,
so an interrupted run continues where it stopped. Jobs run in parallel, one
single-threaded CPU worker each, behind a progress bar.

Pilot (first 2 folds of one cell, small budget):
    python -m reproducible_benchmark.scripts.run_temporal_search --tag pilot \
        --models gru tcn --dates "Jul 1" --protocols loyo --max-folds 2

Assemble outputs from whatever folds are finished:
    python -m reproducible_benchmark.scripts.run_temporal_search --tag final --assemble-only
"""

from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import asdict

import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from reproducible_benchmark.config import TABLE_DIR, TARGET, ensure_output_dirs
from reproducible_benchmark.cv import metrics
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.predictions import prediction_rows, validate_oof_frame
from reproducible_benchmark.provenance import file_sha256
from reproducible_benchmark.temporal_search import SearchBudget
from reproducible_benchmark.temporal_search_benchmark import outer_folds, run_fold

DATES = [d.label for d in FORECAST_DATES[1:]]  # no monthly sequence on Apr 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="final", help="output subfolder; keep pilots separate")
    parser.add_argument("--models", nargs="+", default=["gru", "tcn"])
    parser.add_argument("--dates", nargs="+", default=DATES)
    parser.add_argument("--protocols", nargs="+", default=["loyo", "wf", "loso"])
    parser.add_argument("--max-folds", type=int, default=None, help="pilot: first N folds per cell")
    parser.add_argument("--n-trials", type=int, default=SearchBudget.n_trials)
    parser.add_argument("--n-finalists", type=int, default=SearchBudget.n_finalists)
    parser.add_argument("--finalist-seeds", type=int, default=SearchBudget.finalist_seeds)
    parser.add_argument("--n-seeds", type=int, default=SearchBudget.n_seeds)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--assemble-only", action="store_true")
    return parser.parse_args()


def assemble(out_dir: str, fold_dir: str) -> None:
    sha = file_sha256()
    oof, folds, tuning, origins = [], [], [], set()
    for name in sorted(os.listdir(fold_dir)):
        if not name.endswith(".pkl"):
            continue
        with open(os.path.join(fold_dir, name), "rb") as handle:
            r = pickle.load(handle)
        model, date_label, protocol, fold = r["task"]
        if r["data_sha256"] != sha:
            raise ValueError(f"{name} was computed on different data ({r['data_sha256'][:12]} != {sha[:12]})")
        origins.add((r["code_commit"], r["code_dirty"], tuple(sorted(r["budget"].items()))))
        date_order = next(i for i, d in enumerate(FORECAST_DATES) if d.label == date_label)
        meta = {**r["metadata"], "experiment": "neural_tuned", "variant": "with_nass", "date_label": date_label,
                "date_order": date_order, "data_sha256": sha, "selection_method": "full_candidate_pool_temporal_split_v1",
                "n_temporal_channels": r["n_temporal_channels"], "n_static_features": r["n_static_features"]}
        ensemble = r["predictions"].mean(axis=0)
        for seed, pred in [*enumerate(r["predictions"]), ("ensemble", ensemble)]:
            oof.extend(prediction_rows(r["test"], pred, protocol=protocol, fold=fold, model=model,
                                       target=TARGET, metadata={**meta, "seed": str(seed)}))
            folds.append({"model": model, "date_label": date_label, "date_order": date_order, "protocol": protocol,
                          "fold": fold, "seed": str(seed), "n": len(pred), "r2": metrics(r["y_test"], pred)["r2"]})
        tuning.append({"model": model, "date_label": date_label, "protocol": protocol, "fold": fold,
                       "config_trial": r["config_trial"], "epochs": r["epochs"], "inner_rmse": r["inner_score_rmse"], "seconds": r["seconds"],
                       "n_inner_splits": r["n_inner_splits"], "hit_max_epochs": r["epochs"] >= r["config"]["max_epochs"],
                       "code_commit": r["code_commit"],
                       "n_diverged_inner_fits": sum(h.get("diverged", False) for t in r["trials"]
                                                     for run in t["runs"] for h in run),
                       **{f"cfg_{k}": v for k, v in r["config"].items()}, **{f"budget_{k}": v for k, v in r["budget"].items()}})
    if not oof:
        print("No finished folds yet.")
        return
    if len(origins) > 1:
        raise ValueError(f"Folds come from different code commits or budgets: {sorted(origins)}")
    commit, dirty, _ = next(iter(origins))
    if dirty:
        print("WARNING: folds were computed with uncommitted code changes.")
    print(f"All folds: data {sha[:12]}, code {commit[:10]}")
    oof = pd.DataFrame(oof)
    for _, part in oof.groupby("seed"):
        validate_oof_frame(part)
    keys = ["model", "date_label", "date_order", "protocol", "seed"]
    results = pd.DataFrame([{**dict(zip(keys, k)), **metrics(g["observed"], g["predicted"])}
                            for k, g in oof.groupby(keys)])
    single = results[results["seed"] != "ensemble"]
    summary = single.groupby(keys[:-1]).agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                                            rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std")).reset_index()
    ens = results[results["seed"] == "ensemble"].set_index(keys[:-1])[["r2", "rmse"]].add_prefix("ensemble_")
    summary = summary.join(ens, on=keys[:-1]).sort_values(["model", "date_order", "protocol"])
    oof.to_csv(os.path.join(out_dir, "neural_tuned_oof.csv"), index=False)
    pd.DataFrame(folds).to_csv(os.path.join(out_dir, "neural_tuned_per_fold.csv"), index=False)
    pd.DataFrame(tuning).to_csv(os.path.join(out_dir, "neural_tuned_tuning.csv"), index=False)
    results.to_csv(os.path.join(out_dir, "neural_tuned_results_by_seed.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "neural_tuned_results.csv"), index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    out_dir = str(TABLE_DIR / "neural_tuned" / args.tag)
    fold_dir = os.path.join(out_dir, "folds")
    os.makedirs(fold_dir, exist_ok=True)
    budget = SearchBudget(args.n_trials, args.n_finalists, args.finalist_seeds, args.n_seeds)
    if not args.assemble_only:
        tasks = [(m, d, p, f) for m in args.models for d in args.dates for p in args.protocols
                 for f in outer_folds(p)[: args.max_folds]]
        paths = {t: os.path.join(fold_dir, "__".join(map(str, t)).replace(" ", "_") + ".pkl") for t in tasks}
        todo = [t for t in tasks if not os.path.exists(paths[t])]
        for t in todo:  # stale failures from an earlier attempt are retried
            if os.path.exists(paths[t] + ".error"):
                os.remove(paths[t] + ".error")
        print(f"{len(tasks)} outer folds requested, {len(tasks) - len(todo)} already done, {len(todo)} to run; "
              f"budget={asdict(budget)}, workers={args.n_jobs}")
        jobs = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
            delayed(run_fold)(t, budget, paths[t]) for t in todo)
        for _ in tqdm(jobs, total=len(todo), unit="fold", desc="neural search", smoothing=0.05):
            pass
        failed = [p for p in os.listdir(fold_dir) if p.endswith(".error")]
        if failed:
            print(f"WARNING: {len(failed)} folds failed; see *.error in {fold_dir}. "
                  "Rerunning the same command retries only unfinished folds.")
    assemble(out_dir, fold_dir)


if __name__ == "__main__":
    main()
