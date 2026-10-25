"""Run nested HGB sensitivity for feature caps 40, 65, 81, and 100."""

from __future__ import annotations

import pandas as pd

from reproducible_benchmark.config import TABLE_DIR, TARGET, ensure_output_dirs
from reproducible_benchmark.cv import evaluate_all_protocols_nested_selection
from reproducible_benchmark.data import load_benchmark_matrix
from reproducible_benchmark.feature_selection import (
    SelectionConfig,
    end_of_season_candidate_features,
)
from reproducible_benchmark.predictions import validate_oof_frame
from reproducible_benchmark.provenance import file_sha256

FEATURE_CAPS = (40, 65, 81, 100)


def main() -> None:
    ensure_output_dirs()
    data = load_benchmark_matrix()
    candidates = end_of_season_candidate_features(data, with_nass=True)
    data_hash = file_sha256()
    rows: list[dict] = []
    fold_rows: list[dict] = []
    selection_rows: list[dict] = []
    oof_rows: list[dict] = []

    for cap in FEATURE_CAPS:
        result = evaluate_all_protocols_nested_selection(
            data,
            candidates,
            TARGET,
            "hgb",
            selection_config=SelectionConfig(max_features=cap),
            metadata={
                "experiment": "feature_cap_sensitivity",
                "variant": "with_crop_reports",
                "feature_cap": cap,
                "data_sha256": data_hash,
            },
        )
        row: dict[str, object] = {
            "model": "hgb",
            "feature_cap": cap,
            "n_candidates": len(candidates),
            "data_sha256": data_hash,
        }
        for protocol, values in result.items():
            for metric in ("r2", "rmse", "mae", "r", "mbe", "rrmse"):
                row[f"{protocol}_{metric}"] = values[metric]
            fold_rows.extend(
                {
                    **fold,
                    "model": "hgb",
                    "protocol": protocol,
                    "feature_cap": cap,
                    "data_sha256": data_hash,
                }
                for fold in values["folds"]
            )
            selection_rows.extend(values["selection_rows"])
            oof_rows.extend(values["predictions"])
        rows.append(row)

    oof = pd.DataFrame(oof_rows)
    validate_oof_frame(oof)
    outputs = {
        "summary": (pd.DataFrame(rows), "feature_cap_sensitivity.csv"),
        "folds": (pd.DataFrame(fold_rows), "feature_cap_sensitivity_folds.csv"),
        "selection": (
            pd.DataFrame(selection_rows),
            "feature_cap_sensitivity_selection.csv",
        ),
        "oof": (oof, "feature_cap_sensitivity_oof.csv"),
    }
    for label, (frame, filename) in outputs.items():
        path = TABLE_DIR / filename
        frame.to_csv(path, index=False)
        print(f"Wrote {label}: {path}")


if __name__ == "__main__":
    main()
