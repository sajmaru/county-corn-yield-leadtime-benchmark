"""Run the nested tabular tuning (Workstream C) over every outer fold (resumable).

One job = one (model, experiment, date, protocol, outer fold), cached as a
pickle under ``outputs/tables/tabular_tuned/<tag>/folds/``. Re-running skips
finished folds, so an interrupted run continues where it stopped.

Smoke test (first fold of two cells, tiny budget):
    python -m reproducible_benchmark.scripts.run_tabular_tuned --tag smoke \\
        --dates "Aug 1" --experiments leadtime --protocols wf --max-folds 1 --n-trials 3

Assemble outputs from whatever folds are finished:
    python -m reproducible_benchmark.scripts.run_tabular_tuned --tag final --assemble-only
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from dataclasses import asdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from reproducible_benchmark.config import TABLE_DIR, TARGET, ensure_output_dirs
from reproducible_benchmark.cv import metrics
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.nested_common import PROTOCOLS, outer_folds
from reproducible_benchmark.predictions import prediction_rows, validate_oof_frame
from reproducible_benchmark.provenance import file_sha256
from reproducible_benchmark.tabular_tuning import BROAD_POOL, TABULAR_MODELS, TabularBudget, run_fold

DATES = [d.label for d in FORECAST_DATES]
DATE_ORDER = {label: i for i, label in enumerate([*DATES, BROAD_POOL])}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="final", help="output subfolder; keep smoke/pilot runs separate")
    parser.add_argument("--models", nargs="+", default=list(TABULAR_MODELS))
    parser.add_argument("--experiments", nargs="+", default=["leadtime", "model_comparison"])
    parser.add_argument("--dates", nargs="+", default=DATES, help="lead-time dates")
    parser.add_argument("--protocols", nargs="+", default=list(PROTOCOLS))
    parser.add_argument("--max-folds", type=int, default=None, help="pilot: first N folds per cell")
    for field, default in asdict(TabularBudget()).items():
        parser.add_argument(f"--{field.replace('_', '-')}", type=int, default=default)
    parser.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--order-file", help="fold-file stems (one per line), longest first; must list every task")
    parser.add_argument("--assemble-only", action="store_true")
    return parser.parse_args()


def build_tasks(args) -> list[tuple]:
    cells = [("leadtime", d) for d in args.dates if "leadtime" in args.experiments]
    if "model_comparison" in args.experiments:
        cells.append(("model_comparison", BROAD_POOL))
    tasks = [(m, e, d, p, f) for m in args.models for e, d in cells for p in args.protocols
             for f in outer_folds(p)[: args.max_folds]]
    stem = lambda t: "__".join(map(str, t)).replace(" ", "_")  # noqa: E731 - same as the fold file name
    if args.order_file:  # start the slowest folds first so the last wave is short (known durations)
        rank = {line.strip(): i for i, line in enumerate(open(args.order_file)) if line.strip()}
        return sorted(tasks, key=lambda t: rank[stem(t)])  # KeyError = task missing from the file
    # Largest pools first (broad pool, End of season, ...); models interleaved so long HGB/RF
    # jobs start early but never fill every worker at once (RF forests are memory-heavy).
    return sorted(tasks, key=lambda t: (-DATE_ORDER[t[2]], TABULAR_MODELS.index(t[0])))


def assemble(out_dir: str, fold_dir: str) -> None:
    sha = file_sha256()
    oof, per_fold, tuning, trials, depths, origins = [], [], [], [], [], set()
    for name in sorted(os.listdir(fold_dir)):
        if not name.endswith(".pkl"):
            continue
        with open(os.path.join(fold_dir, name), "rb") as handle:
            r = pickle.load(handle)
        model, experiment, date_label, protocol, fold = r["task"]
        if r["data_sha256"] != sha:
            raise ValueError(f"{name} was computed on different data ({r['data_sha256'][:12]} != {sha[:12]})")
        origins.add((r["code_commit"], r["code_dirty"], tuple(sorted(r["budget"].items()))))
        cell = {"model": model, "experiment": experiment, "date_label": date_label,
                "date_order": DATE_ORDER[date_label], "protocol": protocol, "fold": fold}
        for pipeline, p in r["pipelines"].items():
            meta = {**r["metadata"], "experiment": experiment, "date_label": date_label,
                    "date_order": DATE_ORDER[date_label],
                    "variant": "with_nass" if experiment == "leadtime" else "with_crop_reports",
                    "data_sha256": sha, "pipeline": pipeline, "screen_k": p["k"], "n_selected": p["k"],
                    "selection_method": "nested_rf_treeshap_tuned_depth_v1", "tuning_method": r["method"]}
            for seed, pred in enumerate(p["predictions"]):
                oof.extend(prediction_rows(r["test"], pred, protocol=protocol, fold=fold, model=model,
                                           target=TARGET, metadata={**meta, "seed": str(seed)}))
                per_fold.append({**cell, "pipeline": pipeline, "seed": str(seed), "n": len(pred),
                                 "r2": metrics(r["y_test"], pred)["r2"]})
            tuning.append({**cell, "pipeline": pipeline, "k": p["k"], "pool_size": r["pool_size"],
                           "k_is_all": p["k"] == r["pool_size"], "params": json.dumps(p["params"], sort_keys=True),
                           "inner_rmse": float(np.sqrt(p["inner_mse"])), "rounds": p.get("rounds"),
                           "hit_max_rounds": (p.get("rounds") or 0) >= r["budget"]["hgb_max_rounds"],
                           "trial": p.get("trial"), "boundary": ";".join(p.get("boundary", [])) or "none",
                           "n_nonzero": p.get("n_nonzero"), "nonconverged": p.get("nonconverged"),
                           "n_inner_splits": r["n_inner_splits"], "seconds": r["seconds"],
                           "code_commit": r["code_commit"]})
        trials.extend({**cell, **t, "config": json.dumps(t["config"], sort_keys=True),
                       "score_rmse": float(np.sqrt(t["score_mse"]))} for t in r.get("trial_log", []))
        depths.extend({**cell, **d, "params": json.dumps(d["params"], sort_keys=True),
                       "inner_rmse": float(np.sqrt(d["inner_mse"])), "boundary": ";".join(d["boundary"]) or "none"}
                      for d in r.get("depth_log", []))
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
    for _, part in oof.groupby(["pipeline", "seed"]):
        validate_oof_frame(part)
    keys = ["model", "experiment", "date_label", "date_order", "protocol", "pipeline"]
    by_seed = pd.DataFrame([{**dict(zip([*keys, "seed"], k)), **metrics(g["observed"], g["predicted"])}
                            for k, g in oof.groupby([*keys, "seed"])])
    summary = by_seed.groupby(keys).agg(r2_mean=("r2", "mean"), r2_sd=("r2", "std"), rmse_mean=("rmse", "mean"),
                                        n_seeds=("seed", "nunique")).reset_index()
    summary = summary.sort_values(["experiment", "date_order", "protocol", "pipeline", "model"])
    outputs = {"oof": oof, "per_fold": pd.DataFrame(per_fold), "tuning": pd.DataFrame(tuning),
               "trials": pd.DataFrame(trials), "depths": pd.DataFrame(depths), "results_by_seed": by_seed,
               "results": summary}
    for label, frame in outputs.items():
        frame.to_csv(os.path.join(out_dir, f"tabular_tuned_{label}.csv"), index=False)
    print(summary[summary["pipeline"] == "tuned"].drop(columns="pipeline")
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    out_dir = str(TABLE_DIR / "tabular_tuned" / args.tag)
    fold_dir = os.path.join(out_dir, "folds")
    os.makedirs(fold_dir, exist_ok=True)
    budget = TabularBudget(**{field: getattr(args, field) for field in asdict(TabularBudget())})
    if not args.assemble_only:
        tasks = build_tasks(args)
        paths = {t: os.path.join(fold_dir, "__".join(map(str, t)).replace(" ", "_") + ".pkl") for t in tasks}
        todo = [t for t in tasks if not os.path.exists(paths[t])]
        for t in todo:  # stale failures from an earlier attempt are retried
            if os.path.exists(paths[t] + ".error"):
                os.remove(paths[t] + ".error")
        print(f"{len(tasks)} fold jobs requested, {len(tasks) - len(todo)} already done, {len(todo)} to run; "
              f"budget={asdict(budget)}, workers={args.n_jobs}")
        jobs = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(
            delayed(run_fold)(t, budget, paths[t]) for t in todo)
        for _ in tqdm(jobs, total=len(todo), unit="fold", desc="tabular tuning", smoothing=0.05):
            pass
        failed = [p for p in os.listdir(fold_dir) if p.endswith(".error")]
        if failed:
            print(f"WARNING: {len(failed)} folds failed; see *.error in {fold_dir}. "
                  "Rerunning the same command retries only unfinished folds.")
    assemble(out_dir, fold_dir)


if __name__ == "__main__":
    main()
