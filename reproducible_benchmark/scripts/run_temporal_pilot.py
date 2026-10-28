"""Run the GRU/TCN temporal-model pilot: WF protocol, End of Season, with NASS.

Compares against the existing HGB canonical results on year-cluster
bootstrapped confidence intervals and a paired per-year significance test,
using the exact same metrics/interval code as the rest of the benchmark.
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import r2_score

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs
from reproducible_benchmark.data import load_benchmark_matrix
from reproducible_benchmark.features import FORECAST_DATES
from reproducible_benchmark.predictions import validate_oof_frame
from reproducible_benchmark.provenance import file_sha256
from reproducible_benchmark.temporal_cv import walk_forward_temporal
from reproducible_benchmark.uncertainty import cluster_bootstrap_intervals

END_OF_SEASON = FORECAST_DATES[-1]
MODELS = ("gru", "tcn")


def main() -> None:
    ensure_output_dirs()
    data = load_benchmark_matrix()
    data_sha256 = file_sha256()

    summary_rows = []
    all_oof = []
    for model_name in MODELS:
        print(f"Running temporal pilot: {model_name} (WF, End of season, with NASS)")
        result = walk_forward_temporal(
            data,
            END_OF_SEASON,
            model_name,
            with_nass=True,
            metadata={
                "variant": "with_nass",
                "date_label": END_OF_SEASON.label,
                "date_order": len(FORECAST_DATES) - 1,
                "data_sha256": data_sha256,
            },
        )
        summary_rows.append(
            {
                "model": model_name,
                "protocol": "wf",
                "date_label": END_OF_SEASON.label,
                "n": len(result["predictions"]),
                "r2": result["r2"],
                "rmse": result["rmse"],
                "mae": result["mae"],
                "r": result["r"],
                "mbe": result["mbe"],
                "rrmse": result["rrmse"],
            }
        )
        all_oof.extend(result["predictions"])
        print(f"  {model_name}: WF R2={result['r2']:.4f} RMSE={result['rmse']:.3f}")

    summary = pd.DataFrame(summary_rows)
    summary_path = TABLE_DIR / "temporal_pilot_results.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    oof = pd.DataFrame(all_oof)
    validate_oof_frame(oof)
    oof_path = TABLE_DIR / "temporal_pilot_oof.csv"
    oof.to_csv(oof_path, index=False)
    print(f"Wrote {oof_path}")

    intervals = cluster_bootstrap_intervals(
        oof, group_columns=["experiment", "model", "protocol", "variant"], n_boot=2000, seed=42
    )
    intervals_path = TABLE_DIR / "temporal_pilot_intervals.csv"
    intervals.to_csv(intervals_path, index=False)
    print(f"Wrote {intervals_path}")

    significance = _paired_significance_vs_hgb(oof)
    if significance is not None:
        significance_path = TABLE_DIR / "temporal_pilot_significance.csv"
        significance.to_csv(significance_path, index=False)
        print(f"Wrote {significance_path}")

    _print_comparison(intervals, significance)


def _paired_significance_vs_hgb(oof: pd.DataFrame) -> pd.DataFrame | None:
    """Paired per-year R2 test against HGB on the identical WF years.

    Reuses the already-generated canonical ``leadtime_per_fold.csv`` rather
    than refitting HGB, since both runs share the exact same WF year folds.
    """
    hgb_path = TABLE_DIR / "leadtime_per_fold.csv"
    if not hgb_path.exists():
        print("leadtime_per_fold.csv not found; skipping paired significance test.")
        return None
    hgb_fold = pd.read_csv(hgb_path, dtype={"fold": str})
    hgb_fold = hgb_fold[
        (hgb_fold["model"] == "hgb")
        & (hgb_fold["date_label"] == END_OF_SEASON.label)
        & (hgb_fold["variant"] == "with_nass")
        & (hgb_fold["protocol"] == "wf")
    ]
    hgb_r2 = hgb_fold.set_index(hgb_fold["fold"].astype(int))["r2"]

    rows = []
    for model_name in MODELS:
        subset = oof[oof["model"] == model_name]
        per_year = subset.groupby("year").apply(
            lambda group: r2_score(group["observed"], group["predicted"])
        )
        paired = pd.DataFrame({"hgb": hgb_r2, "temporal": per_year}).dropna()
        if len(paired) < 3:
            continue
        delta = paired["hgb"] - paired["temporal"]
        t_stat, t_p = ttest_rel(paired["hgb"], paired["temporal"])
        w_stat, w_p = wilcoxon(paired["hgb"], paired["temporal"])
        rows.append(
            {
                "comparison": f"HGB vs {model_name.upper()}",
                "n_years": len(paired),
                "mean_delta_r2_hgb_minus_temporal": float(delta.mean()),
                "median_delta_r2_hgb_minus_temporal": float(delta.median()),
                "paired_t": float(t_stat),
                "paired_t_p": float(t_p),
                "wilcoxon_w": float(w_stat),
                "wilcoxon_p": float(w_p),
            }
        )
    return pd.DataFrame(rows) if rows else None


def _print_comparison(intervals: pd.DataFrame, significance: pd.DataFrame | None) -> None:
    r2 = intervals[intervals["metric"] == "r2"]
    print("\n=== Temporal pilot vs. canonical HGB (WF, End of season, with NASS) ===")
    for _, row in r2.iterrows():
        print(
            f"  {row['model']:>5}: R2={row['estimate']:.4f} "
            f"[{row['ci_low']:.4f}, {row['ci_high']:.4f}] (n={int(row['n'])}, "
            f"{int(row['n_year_clusters'])} year clusters)"
        )
    hgb_r2 = _load_canonical_hgb_r2()
    if hgb_r2 is not None:
        print(f"  (canonical)   hgb: WF R2={hgb_r2:.4f} (from leadtime_main_results.csv)")
    else:
        print("  (canonical hgb R2 not found -- run leadtime_main_results.csv first for comparison)")

    if significance is not None:
        print("\n=== Paired per-year significance vs. HGB (same 21 WF years) ===")
        for _, row in significance.iterrows():
            print(
                f"  {row['comparison']}: mean delta R2={row['mean_delta_r2_hgb_minus_temporal']:.4f} "
                f"paired_t_p={row['paired_t_p']:.4f} wilcoxon_p={row['wilcoxon_p']:.4f} "
                f"(n={int(row['n_years'])} years)"
            )


def _load_canonical_hgb_r2() -> float | None:
    path = TABLE_DIR / "leadtime_main_results.csv"
    if not path.exists():
        return None
    results = pd.read_csv(path)
    row = results[
        (results["model"] == "hgb")
        & (results["date_label"] == END_OF_SEASON.label)
        & (results["variant"] == "with_nass")
    ]
    if row.empty:
        return None
    return float(row["wf_r2"].iloc[0])


if __name__ == "__main__":
    main()
