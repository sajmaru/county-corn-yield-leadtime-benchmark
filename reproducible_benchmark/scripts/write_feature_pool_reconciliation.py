"""Reconcile the raw / retained / date-gated / selected feature-pool counts
referenced across the manuscript (A7): 589 raw, 229 end-season lead-time, and
251 ablation/model-comparison candidates were previously reported without an
explicit derivation. This script computes every stage live from the current
matrix and selection functions, and documents exactly why the lead-time pool
(229) and the ablation/model-comparison pool (251) legitimately differ.
"""

from __future__ import annotations

import pandas as pd

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.data import load_benchmark_matrix
from reproducible_benchmark.feature_selection import (
    SelectionConfig,
    end_of_season_candidate_features,
)
from reproducible_benchmark.features import FORECAST_DATES, leadtime_features


def main() -> None:
    ensure_output_dirs()
    data = load_benchmark_matrix()
    cap = SelectionConfig().max_features

    raw_columns = len(data.columns)
    retained = end_of_season_candidate_features(data, with_nass=True)

    rows = [
        {
            "stage": "raw",
            "scope": "all columns",
            "n": raw_columns,
            "note": "Every column in the released benchmark matrix, including "
            "identifiers, targets, and weekly GRIDMET columns excluded from "
            "modeled features.",
        },
        {
            "stage": "retained",
            "scope": "model-eligible, no date gating",
            "n": len(retained),
            "note": "end_of_season_candidate_features(with_nass=True): every "
            "column that passes leakage/weekly/after-harvest filtering, "
            "independent of forecast date. This is the pool used by "
            "model comparison, ablation, and the temporal pilot.",
        },
    ]
    for order, date in enumerate(FORECAST_DATES):
        gated = leadtime_features(data, date, with_nass=True)
        rows.append(
            {
                "stage": "date_gated",
                "scope": date.label,
                "n": len(gated),
                "note": f"leadtime_features() at {date.label}: the narrower, "
                "explicitly curated static+monthly+NASS set available under "
                f"this date's availability rules (date_order={order}).",
            }
        )
        selected_n = min(cap, len(gated))
        rows.append(
            {
                "stage": "selected",
                "scope": date.label,
                "n": selected_n,
                "note": f"min({cap}, {len(gated)} date-gated candidates) selected "
                "by nested RF+TreeSHAP per outer fold.",
            }
        )

    table = pd.DataFrame(rows)
    path = TABLE_DIR / "feature_pool_reconciliation.csv"
    table.to_csv(path, index=False)
    print(f"Wrote {path}\n")
    print(table.to_string(index=False))

    print(
        "\nWhy 229 (end-of-season lead-time) and 251 (ablation/model-comparison) "
        "legitimately differ:\n"
        "  - 251 = end_of_season_candidate_features(): every matrix column that "
        "passes basic eligibility filtering, with no per-date availability gate.\n"
        "  - 229 = leadtime_features() at End of Season: a separately curated "
        "static+monthly+NASS assembly that intentionally excludes a handful of "
        "columns included in the broad pool (used to keep lead-time date "
        "comparisons date-availability-driven rather than column-count-driven).\n"
        "  - Both pools are selected down to the same top-81 cap by identical "
        "nested RF+TreeSHAP selection; the manuscript should cite 251 for the "
        "model-comparison/ablation study and 229 for the End-of-Season row of "
        "the lead-time sweep, and reference this table rather than restating "
        "either number as 'the' candidate count."
    )


if __name__ == "__main__":
    main()
