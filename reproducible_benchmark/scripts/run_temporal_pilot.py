"""Run the full GRU/TCN temporal-model sweep: all protocols, all applicable dates.

Covers LOYO, WF, and LOSO at Jun 1 through End of Season (five forecast dates)
for both GRU and TCN, with NASS crop reports included. Apr 1 is excluded by
design: it has zero monthly observations (pre-season), so there is no
sequence for a temporal encoder to model -- this is a structural property of
the data, not a methodological gap.

Produces the same granularity of output as the tabular model sweep: pooled
metrics per (date, protocol, model), WF-only year-cluster bootstrap intervals
(matching this project's existing uncertainty scope), and paired per-fold
significance tests against canonical HGB across every protocol and date.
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
from reproducible_benchmark.temporal_cv import evaluate_all_protocols_temporal
from reproducible_benchmark.uncertainty import cluster_bootstrap_intervals

# Apr 1 has max_month=0 (no monthly observations yet); a temporal encoder has
# nothing to encode, so it is excluded rather than degraded into a no-op.
TEMPORAL_DATES = FORECAST_DATES[1:]
MODELS = ("gru", "tcn")
PROTOCOLS = ("loyo", "wf", "loso")


def main() -> None:
    ensure_output_dirs()
    data = load_benchmark_matrix()
    data_sha256 = file_sha256()

    summary_rows: list[dict] = []
    fold_rows: list[dict] = []
    all_oof: list[dict] = []

    for date_order, date in enumerate(FORECAST_DATES):
        if date not in TEMPORAL_DATES:
            continue
        for model_name in MODELS:
            print(f"Running temporal sweep: {model_name} / {date.label} (all protocols)")
            results = evaluate_all_protocols_temporal(
                data,
                date,
                model_name,
                with_nass=True,
                metadata={
                    "variant": "with_nass",
                    "date_label": date.label,
                    "date_order": date_order,
                    "data_sha256": data_sha256,
                },
            )
            for protocol, result in results.items():
                summary_rows.append(
                    {
                        "model": model_name,
                        "date_label": date.label,
                        "date_order": date_order,
                        "protocol": protocol,
                        "n": len(result["predictions"]),
                        "r2": result["r2"],
                        "rmse": result["rmse"],
                        "mae": result["mae"],
                        "r": result["r"],
                        "mbe": result["mbe"],
                        "rrmse": result["rrmse"],
                    }
                )
                fold_rows.extend(
                    {
                        **fold,
                        "model": model_name,
                        "date_label": date.label,
                        "date_order": date_order,
                        "protocol": protocol,
                    }
                    for fold in result["folds"]
                )
                all_oof.extend(result["predictions"])
                print(f"  {model_name} / {date.label} / {protocol}: R2={result['r2']:.4f}")

    summary = pd.DataFrame(summary_rows)
    summary_path = TABLE_DIR / "temporal_pilot_results.csv"
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {summary_path}")

    folds = pd.DataFrame(fold_rows)
    folds_path = TABLE_DIR / "temporal_pilot_per_fold.csv"
    folds.to_csv(folds_path, index=False)
    print(f"Wrote {folds_path}")

    oof = pd.DataFrame(all_oof)
    validate_oof_frame(oof)
    oof_path = TABLE_DIR / "temporal_pilot_oof.csv"
    oof.to_csv(oof_path, index=False)
    print(f"Wrote {oof_path}")

    wf_oof = oof[oof["protocol"] == "wf"]
    intervals = cluster_bootstrap_intervals(
        wf_oof,
        group_columns=["experiment", "model", "protocol", "variant", "date_label", "date_order"],
        n_boot=2000,
        seed=42,
    )
    intervals_path = TABLE_DIR / "temporal_pilot_intervals.csv"
    intervals.to_csv(intervals_path, index=False)
    print(f"Wrote {intervals_path}")

    significance = _paired_significance_vs_hgb(folds)
    if significance is not None:
        significance_path = TABLE_DIR / "temporal_pilot_significance.csv"
        significance.to_csv(significance_path, index=False)
        print(f"Wrote {significance_path}")

    _print_comparison(summary, significance)


def _paired_significance_vs_hgb(folds: pd.DataFrame) -> pd.DataFrame | None:
    """Paired per-fold R2 test against HGB for every (date, protocol, model).

    Reuses the already-generated canonical ``leadtime_per_fold.csv`` rather
    than refitting HGB, since both runs share identical folds at each date.
    """
    hgb_path = TABLE_DIR / "leadtime_per_fold.csv"
    if not hgb_path.exists():
        print("leadtime_per_fold.csv not found; skipping paired significance test.")
        return None
    hgb_all = pd.read_csv(hgb_path, dtype={"fold": str})
    hgb_all = hgb_all[(hgb_all["model"] == "hgb") & (hgb_all["variant"] == "with_nass")]

    rows = []
    for date in TEMPORAL_DATES:
        for protocol in PROTOCOLS:
            hgb_fold = hgb_all[(hgb_all["date_label"] == date.label) & (hgb_all["protocol"] == protocol)]
            hgb_r2 = hgb_fold.set_index(hgb_fold["fold"].astype(str))["r2"]
            for model_name in MODELS:
                subset = folds[
                    (folds["model"] == model_name)
                    & (folds["date_label"] == date.label)
                    & (folds["protocol"] == protocol)
                ]
                temporal_r2 = subset.set_index(subset["fold"].astype(str))["r2"]
                paired = pd.DataFrame({"hgb": hgb_r2, "temporal": temporal_r2}).dropna()
                if len(paired) < 3:
                    continue
                delta = paired["hgb"] - paired["temporal"]
                t_stat, t_p = ttest_rel(paired["hgb"], paired["temporal"])
                w_stat, w_p = wilcoxon(paired["hgb"], paired["temporal"])
                rows.append(
                    {
                        "date_label": date.label,
                        "protocol": protocol,
                        "comparison": f"HGB vs {model_name.upper()}",
                        "n_folds": len(paired),
                        "mean_delta_r2_hgb_minus_temporal": float(delta.mean()),
                        "median_delta_r2_hgb_minus_temporal": float(delta.median()),
                        "paired_t": float(t_stat),
                        "paired_t_p": float(t_p),
                        "wilcoxon_w": float(w_stat),
                        "wilcoxon_p": float(w_p),
                    }
                )
    return pd.DataFrame(rows) if rows else None


def _print_comparison(summary: pd.DataFrame, significance: pd.DataFrame | None) -> None:
    print("\n=== Temporal sweep WF R2 by date (vs. canonical HGB) ===")
    hgb_main = _load_canonical_hgb_results()
    wf_summary = summary[summary["protocol"] == "wf"].sort_values(["date_order", "model"])
    for _, row in wf_summary.iterrows():
        print(f"  {row['model']:>4} / {row['date_label']:>14}: WF R2={row['r2']:.4f}")
    if hgb_main is not None:
        for _, row in hgb_main.iterrows():
            print(f"  hgb  / {row['date_label']:>14}: WF R2={row['wf_r2']:.4f} (canonical)")

    if significance is not None:
        print("\n=== Paired per-fold significance vs. HGB (all dates/protocols) ===")
        for _, row in significance.sort_values(["date_label", "protocol", "comparison"]).iterrows():
            flag = "*" if row["paired_t_p"] < 0.05 else " "
            print(
                f"  {flag} {row['date_label']:>14} / {row['protocol']:>4} / {row['comparison']}: "
                f"delta R2={row['mean_delta_r2_hgb_minus_temporal']:.4f} "
                f"t_p={row['paired_t_p']:.4f} wilcoxon_p={row['wilcoxon_p']:.4f} (n={int(row['n_folds'])})"
            )


def _load_canonical_hgb_results() -> pd.DataFrame | None:
    path = TABLE_DIR / "leadtime_main_results.csv"
    if not path.exists():
        return None
    results = pd.read_csv(path)
    return results[
        (results["model"] == "hgb")
        & (results["variant"] == "with_nass")
        & (results["date_label"].isin([date.label for date in TEMPORAL_DATES]))
    ]


if __name__ == "__main__":
    main()
