"""Compute year-cluster metric intervals and paired lead-time effects."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.predictions import validate_oof_frame
from reproducible_benchmark.provenance import file_sha256
from reproducible_benchmark.uncertainty import (
    adjacent_date_effects,
    cluster_bootstrap_intervals,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    current_hash = file_sha256()

    baseline = _load_oof(TABLE_DIR / "wf_historical_baseline_oof.csv", current_hash)
    baseline_intervals = cluster_bootstrap_intervals(
        baseline,
        group_columns=["experiment", "model", "protocol", "comparison_sample"],
        n_boot=args.n_boot,
        seed=args.seed,
    )
    _write(baseline_intervals, TABLE_DIR / "wf_historical_baseline_intervals.csv")

    model_path = TABLE_DIR / "model_comparison_oof_predictions.csv"
    if model_path.exists():
        model = _load_oof(model_path, current_hash)
        model_wf = model[model["protocol"] == "wf"]
        model_intervals = cluster_bootstrap_intervals(
            model_wf,
            group_columns=["experiment", "model", "protocol", "variant"],
            n_boot=args.n_boot,
            seed=args.seed,
        )
        _write(model_intervals, TABLE_DIR / "model_comparison_wf_intervals.csv")
    else:
        print("Model-comparison OOF not present; model intervals remain pending.")

    leadtime_path = TABLE_DIR / "leadtime_oof_predictions.csv"
    if leadtime_path.exists():
        leadtime = _load_oof(leadtime_path, current_hash)
        leadtime_wf = leadtime[leadtime["protocol"] == "wf"]
        intervals = cluster_bootstrap_intervals(
            leadtime_wf,
            group_columns=[
                "experiment",
                "model",
                "date_label",
                "date_order",
                "variant",
            ],
            n_boot=args.n_boot,
            seed=args.seed,
        )
        effects = adjacent_date_effects(
            leadtime_wf, n_boot=args.n_boot, seed=args.seed
        )
        _write(intervals, TABLE_DIR / "leadtime_wf_metric_intervals.csv")
        _write(effects, TABLE_DIR / "leadtime_wf_adjacent_date_effects.csv")
    else:
        print("Lead-time OOF not present; date intervals/effects remain pending.")


def _load_oof(path: Path, current_hash: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    data = pd.read_csv(
        path, dtype={"FIPS": str, "state_fips": str, "fold": str}
    )
    validate_oof_frame(data)
    hashes = data["data_sha256"].dropna().unique()
    if len(hashes) != 1 or hashes[0] != current_hash:
        raise ValueError(f"{path.name} does not match the current input matrix")
    return data


def _write(data: pd.DataFrame, path: Path) -> None:
    data.to_csv(path, index=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
