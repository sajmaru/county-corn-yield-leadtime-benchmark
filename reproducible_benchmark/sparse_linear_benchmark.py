"""Sparse linear (L0, SCAD) runs that mirror every Ridge comparison.

Ridge appears in two experiments, and both are rerun here with only the
estimator changed:

1. **Lead time**: six issue dates, with crop reports, three protocols
   (LOYO / walk-forward / LOSO), via ``leadtime_paper.run_detailed_leadtime``.
2. **Model comparison**: the broad end-of-season candidate pool from
   ``scripts/run_paper_tables.py``.

Both use the same folds, candidate pools, and nested RF/TreeSHAP top-81
selection, refitted inside every outer fold. L0 and SCAD additionally tune
their hyperparameters on inner splits of each outer-training fold; see
``sparse_linear.py``.

Every (experiment, date, model) cell is an independent, resumable job. Outputs
go to ``outputs/tables/sparse_linear/`` so the original tables are never
overwritten.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from .config import STATE_NAMES, TABLE_DIR, TARGET, YEAR_MAX, YEAR_MIN
from .cv import evaluate_all_protocols_nested_selection, set_fold_cache
from .data import load_benchmark_matrix
from .feature_selection import SelectionConfig, end_of_season_candidate_features
from .features import FORECAST_DATES
from .leadtime_paper import flatten_metrics, run_detailed_leadtime
from .predictions import validate_oof_frame
from .sparse_linear import SPARSE_MODELS

SPARSE_TABLE_DIR = TABLE_DIR / "sparse_linear"
JOB_CACHE_DIR = SPARSE_TABLE_DIR / "jobs"
EXPERIMENTS = ("leadtime", "model_comparison")
FRAMES = ("results", "per_fold", "selection", "oof")
WF_MIN_TRAIN_YEARS = 5


@dataclass(frozen=True)
class Job:
    """One independent benchmark cell."""

    experiment: str
    model: str
    date_label: str | None = None

    @property
    def slug(self) -> str:
        date = (self.date_label or "all").lower().replace(" ", "_")
        return f"{self.experiment}__{date}__{self.model}"


def build_jobs(
    models: Iterable[str] = SPARSE_MODELS,
    experiments: Iterable[str] = EXPERIMENTS,
    date_labels: Iterable[str] | None = None,
) -> list[Job]:
    """Return jobs ordered slowest-first (SCAD, late dates) for load balancing."""
    labels = [d.label for d in FORECAST_DATES]
    chosen = list(date_labels) if date_labels else labels
    unknown = set(chosen) - set(labels)
    if unknown:
        raise ValueError(f"Unknown date labels: {sorted(unknown)}")
    jobs: list[Job] = []
    for model in models:
        if model not in SPARSE_MODELS:
            raise ValueError(f"Unknown sparse model: {model}")
        for experiment in experiments:
            if experiment == "leadtime":
                jobs.extend(Job(experiment, model, label) for label in chosen)
            elif experiment == "model_comparison":
                jobs.append(Job(experiment, model))
            else:
                raise ValueError(f"Unknown experiment: {experiment}")
    order = {label: i for i, label in enumerate(labels)}
    return sorted(
        jobs,
        key=lambda job: (job.model != "scad", -order.get(job.date_label, len(labels))),
    )


def run_job(job: Job, data_sha256: str) -> dict[str, pd.DataFrame]:
    """Run one cell and return its results, per-fold, selection, and OOF frames."""
    data = _load_data()
    with threadpool_limits(limits=1, user_api="blas"):
        if job.experiment == "leadtime":
            results, per_fold, _, selection, oof = run_detailed_leadtime(
                data,
                data_sha256=data_sha256,
                models=(job.model,),
                variants=(("with_nass", True),),
                date_labels=(job.date_label,),
            )
            return {"results": results, "per_fold": per_fold, "selection": selection, "oof": oof}
        return _run_model_comparison(data, job.model, data_sha256)


def run_job_cached(
    job: Job, data_sha256: str, cache_dir: Path, claim: bool = False
) -> dict[str, pd.DataFrame] | None:
    """Reuse a finished cell only if it was produced from the same input matrix.

    Finished outer folds are cached under ``<slug>.folds`` so a restart resumes
    per fold. With ``claim`` the call only fills that fold cache (sharing folds
    with other workers) and returns None; a later normal call assembles the cell.
    """
    path = cache_dir / f"{job.slug}.pkl"
    if path.exists():
        cached = pd.read_pickle(path)
        if cached.get("data_sha256") == data_sha256:
            return None if claim else cached["frames"]
    started = time.time()
    set_fold_cache(fold_dir(job, cache_dir), claim=claim)
    try:
        frames = run_job(job, data_sha256)
    finally:
        set_fold_cache(None)
    if claim:
        return None
    pd.to_pickle(
        {"data_sha256": data_sha256, "seconds": time.time() - started, "frames": frames},
        path,
    )
    return frames


def fold_dir(job: Job, cache_dir: Path = JOB_CACHE_DIR) -> Path:
    return cache_dir / f"{job.slug}.folds"


def folds_per_cell() -> int:
    """Outer folds in one cell: LOYO years + walk-forward years + LOSO states."""
    n_years = YEAR_MAX - YEAR_MIN + 1
    return n_years + (n_years - WF_MIN_TRAIN_YEARS) + len(STATE_NAMES)


def progress_snapshot(jobs: Iterable[Job], cache_dir: Path = JOB_CACHE_DIR) -> pd.DataFrame:
    """Return completed outer folds and status for every job."""
    expected = folds_per_cell()
    rows = []
    for job in jobs:
        folds = fold_dir(job, cache_dir)
        if (cache_dir / f"{job.slug}.pkl").exists():
            done, status = expected, "done"
        elif folds.exists():
            done, status = len(list(folds.glob("*.pkl"))), "running"
        else:
            done, status = 0, "queued"
        rows.append(
            {
                "job": job.slug,
                "model": job.model,
                "done": done,
                "expected": expected,
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def combine(job_frames: Iterable[dict[str, pd.DataFrame]]) -> dict[str, pd.DataFrame]:
    """Concatenate job outputs frame by frame and validate the OOF records."""
    job_frames = list(job_frames)
    combined = {
        name: pd.concat([frames[name] for frames in job_frames], ignore_index=True)
        for name in FRAMES
    }
    validate_oof_frame(combined["oof"])
    return combined


def write_outputs(
    experiment: str,
    frames: dict[str, pd.DataFrame],
    table_dir: Path = SPARSE_TABLE_DIR,
) -> dict[str, Path]:
    """Write one experiment's frames as ``sparse_linear_<experiment>_<frame>.csv``."""
    table_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in FRAMES:
        path = table_dir / f"sparse_linear_{experiment}_{name}.csv"
        frames[name].to_csv(path, index=False)
        paths[name] = path
    return paths


@lru_cache(maxsize=1)
def _load_data() -> pd.DataFrame:
    """Load the matrix once per worker process; jobs never mutate it."""
    return load_benchmark_matrix()


def _run_model_comparison(
    data: pd.DataFrame,
    model: str,
    data_sha256: str,
) -> dict[str, pd.DataFrame]:
    candidates = end_of_season_candidate_features(data, with_nass=True)
    config = SelectionConfig()
    result = evaluate_all_protocols_nested_selection(
        data,
        candidates,
        TARGET,
        model,
        selection_config=config,
        metadata={
            "experiment": "model_comparison",
            "variant": "with_crop_reports",
            "data_sha256": data_sha256,
        },
    )
    row: dict[str, object] = {
        "model": model,
        "n_features": min(len(candidates), config.max_features),
        "n_candidates": len(candidates),
    }
    per_fold, selection, oof = [], [], []
    for protocol, metrics in result.items():
        row.update(flatten_metrics(protocol, metrics))
        per_fold.extend({"model": model, "protocol": protocol, **fold} for fold in metrics["folds"])
        selection.extend({**item, "model": model} for item in metrics["selection_rows"])
        oof.extend(metrics["predictions"])
    return {
        "results": pd.DataFrame([row]),
        "per_fold": pd.DataFrame(per_fold),
        "selection": pd.DataFrame(selection),
        "oof": pd.DataFrame(oof),
    }
