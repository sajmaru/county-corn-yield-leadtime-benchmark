"""Run leak-safe historical walk-forward baselines."""

from __future__ import annotations

import pandas as pd

from reproducible_benchmark.baselines import (
    compare_models_on_baseline_sample,
    historical_wf_baselines,
)
from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.data import load_benchmark_matrix
from reproducible_benchmark.provenance import file_sha256


def main() -> None:
    ensure_output_dirs()
    data = load_benchmark_matrix()
    summary, oof = historical_wf_baselines(data, data_sha256=file_sha256())

    summary_path = TABLE_DIR / "wf_historical_baselines.csv"
    oof_path = TABLE_DIR / "wf_historical_baseline_oof.csv"
    summary.to_csv(summary_path, index=False)
    oof.to_csv(oof_path, index=False)
    print(f"Wrote {summary_path}")
    print(f"Wrote {oof_path}")

    model_oof_path = TABLE_DIR / "model_comparison_oof_predictions.csv"
    if model_oof_path.exists():
        model_oof = pd.read_csv(
            model_oof_path, dtype={"FIPS": str, "state_fips": str, "fold": str}
        )
        comparison = compare_models_on_baseline_sample(model_oof, oof)
        comparison_path = TABLE_DIR / "wf_models_on_baseline_sample.csv"
        comparison.to_csv(comparison_path, index=False)
        print(f"Wrote {comparison_path}")
    else:
        print("Model OOF file not present; common-sample model comparison remains pending.")


if __name__ == "__main__":
    main()
