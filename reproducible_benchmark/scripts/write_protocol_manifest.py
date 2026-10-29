"""Write an explicit protocol manifest: fold identities, year/state ranges,
sample sizes, and county-membership stability across WF years.

Answers R1-Q2.2 (clarify WF protocol folds) and R1-Q8.1 (distinguish WF, LOYO,
LOSO roles) with one reproducible table built from already-saved canonical OOF
metadata -- no model refitting required.
"""

from __future__ import annotations

import pandas as pd

from reproducible_benchmark.config import TABLE_DIR, ensure_output_dirs

SOURCE = TABLE_DIR / "model_comparison_oof_predictions.csv"
REFERENCE_MODEL = "hgb"


def build_fold_manifest(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per (protocol, fold) with train/test sample sizes and years."""
    subset = oof[oof["model"] == REFERENCE_MODEL]
    manifest = (
        subset.groupby(["protocol", "fold"])
        .agg(
            n_train=("n_train", "first"),
            n_test=("n_test", "first"),
            train_year_min=("train_year_min", "first"),
            train_year_max=("train_year_max", "first"),
            n_test_counties=("FIPS", "nunique"),
            data_sha256=("data_sha256", "first"),
        )
        .reset_index()
    )
    order = {"loyo": 0, "wf": 1, "loso": 2}
    manifest["protocol_order"] = manifest["protocol"].map(order)
    manifest = manifest.sort_values(["protocol_order", "fold"]).drop(columns="protocol_order")
    return manifest


def county_membership_drift(oof: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year test-county membership changes under WF.

    WF's test set is "all counties reporting that year," so n_test_counties
    naturally varies with NASS reporting coverage, not with a sampling choice.
    This table makes that variation explicit rather than leaving it implicit.
    """
    wf = oof[(oof["model"] == REFERENCE_MODEL) & (oof["protocol"] == "wf")]
    by_year = wf.groupby("fold")["FIPS"].apply(set).sort_index()
    rows = []
    previous_year = None
    previous_set: set[str] | None = None
    for year, counties in by_year.items():
        row = {"year": int(year), "n_counties": len(counties)}
        if previous_set is not None:
            row["added_vs_prior_year"] = len(counties - previous_set)
            row["dropped_vs_prior_year"] = len(previous_set - counties)
        else:
            row["added_vs_prior_year"] = None
            row["dropped_vs_prior_year"] = None
        rows.append(row)
        previous_year, previous_set = year, counties
    return pd.DataFrame(rows)


def main() -> None:
    ensure_output_dirs()
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing {SOURCE}; run run_paper_tables first.")
    oof = pd.read_csv(SOURCE, dtype={"FIPS": str, "fold": str})

    manifest = build_fold_manifest(oof)
    manifest_path = TABLE_DIR / "protocol_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    print(f"Wrote {manifest_path}")

    drift = county_membership_drift(oof)
    drift_path = TABLE_DIR / "wf_county_membership_by_year.csv"
    drift.to_csv(drift_path, index=False)
    print(f"Wrote {drift_path}")

    print("\n=== Protocol summary ===")
    for protocol in ("loyo", "wf", "loso"):
        sub = manifest[manifest["protocol"] == protocol]
        print(
            f"{protocol.upper():5s}: {len(sub)} folds, "
            f"train years {sub['train_year_min'].min()}-{sub['train_year_max'].max()}, "
            f"n_train range {sub['n_train'].min()}-{sub['n_train'].max()}, "
            f"n_test range {sub['n_test'].min()}-{sub['n_test'].max()}"
        )

    print("\n=== WF county-membership drift (year over year) ===")
    print(drift.to_string(index=False))


if __name__ == "__main__":
    main()
