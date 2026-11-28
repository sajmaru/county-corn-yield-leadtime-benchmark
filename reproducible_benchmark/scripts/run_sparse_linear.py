"""Run the L0 and SCAD benchmarks that mirror every Ridge comparison.

Examples::

    python -m reproducible_benchmark.scripts.run_sparse_linear
    python -m reproducible_benchmark.scripts.run_sparse_linear --models l0 --dates "Aug 1"
    python -m reproducible_benchmark.scripts.run_sparse_linear --experiments model_comparison

Finished cells are cached under ``outputs/tables/sparse_linear/jobs`` and reused
only when the input-matrix SHA-256 matches; finished outer folds are cached in
``jobs/<cell>.folds`` so restarts resume per fold. ``--fold-workers N`` spreads
the unfinished folds over N processes. Pass ``--no-resume`` to recompute.
Watch live fold-level progress from another terminal with::

    python -m reproducible_benchmark.scripts.watch_sparse_linear
"""

from __future__ import annotations

import argparse
import os
import shutil

import pandas as pd
from joblib import Parallel, delayed

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.provenance import file_sha256
from reproducible_benchmark.sparse_linear import SPARSE_MODELS
from reproducible_benchmark.sparse_linear_benchmark import (
    EXPERIMENTS,
    JOB_CACHE_DIR,
    build_jobs,
    combine,
    run_job_cached,
    write_outputs,
)

PROTOCOLS = ("loyo", "wf", "loso")
LEGACY_RESULTS = {
    "leadtime": TABLE_DIR / "leadtime_main_results.csv",
    "model_comparison": TABLE_DIR / "model_comparison_clean.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(SPARSE_MODELS), choices=SPARSE_MODELS)
    parser.add_argument(
        "--experiments", nargs="+", default=list(EXPERIMENTS), choices=EXPERIMENTS
    )
    parser.add_argument("--dates", nargs="+", default=None, help="Lead-time date labels.")
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=max(1, (os.cpu_count() or 2) - 1),
        help="Parallel benchmark cells (default: CPU count minus one).",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached cells.")
    parser.add_argument(
        "--fold-workers",
        type=int,
        default=0,
        help="Share unfinished folds across this many processes before assembling cells.",
    )
    return parser.parse_args()


def fill_fold_cache(jobs, data_sha256: str, n_workers: int) -> None:
    """Compute every unfinished outer fold with ``n_workers`` processes."""
    for lock in JOB_CACHE_DIR.glob("*.folds/*.lock"):
        lock.unlink()  # stale claims from an interrupted run
    print(f"Filling fold cache with {n_workers} workers", flush=True)
    Parallel(n_jobs=n_workers)(
        delayed(_claim_worker)(jobs, data_sha256) for _ in range(n_workers)
    )


def _claim_worker(jobs, data_sha256: str) -> None:
    for job in jobs:
        run_job_cached(job, data_sha256, JOB_CACHE_DIR, claim=True)


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    cache_dir = JOB_CACHE_DIR
    if args.no_resume and cache_dir.exists():
        shutil.rmtree(cache_dir)

    data_sha256 = file_sha256()
    jobs = build_jobs(args.models, args.experiments, args.dates)
    print(f"Input SHA-256: {data_sha256}")
    if args.fold_workers:
        fill_fold_cache(jobs, data_sha256, args.fold_workers)
    print(f"Running {len(jobs)} cells on {min(args.n_jobs, len(jobs))} workers", flush=True)

    outputs = Parallel(n_jobs=min(args.n_jobs, len(jobs)), return_as="generator")(
        delayed(run_job_cached)(job, data_sha256, cache_dir) for job in jobs
    )
    by_experiment: dict[str, list] = {}
    for done, (job, frames) in enumerate(zip(jobs, outputs, strict=True), start=1):
        print(f"  [{done}/{len(jobs)}] finished {job.slug}", flush=True)
        by_experiment.setdefault(job.experiment, []).append(frames)

    for experiment, job_frames in by_experiment.items():
        frames = combine(job_frames)
        for name, path in write_outputs(experiment, frames).items():
            print(f"Wrote {name}: {path}")
        print_comparison(experiment, frames["results"])


def print_comparison(experiment: str, results: pd.DataFrame) -> None:
    """Print pooled R2 for the sparse models beside the original Ridge result."""
    columns = [f"{protocol}_r2" for protocol in PROTOCOLS]
    keys = ["date_order", "date_label"] if experiment == "leadtime" else []
    table = results[keys + ["model"] + columns]
    legacy_path = LEGACY_RESULTS[experiment]
    if legacy_path.exists():
        legacy = pd.read_csv(legacy_path)
        legacy = legacy[legacy["model"] == "ridge"]
        if "variant" in legacy:
            legacy = legacy[legacy["variant"] == "with_nass"]
        table = pd.concat([legacy[keys + ["model"] + columns], table], ignore_index=True)
    if keys:
        pivot = table.pivot_table(index=keys, columns="model", values=columns)
    else:
        pivot = table.set_index("model")[columns]
    print(f"\nPooled R2 — {experiment}")
    print(pivot.round(4).to_string())


if __name__ == "__main__":
    main()
