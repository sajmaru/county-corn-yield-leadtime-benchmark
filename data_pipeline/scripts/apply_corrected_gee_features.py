"""Replace archived GEE columns with corrected full-window extracts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_pipeline.config import get_config

KEYS = ["FIPS", "year"]


def apply_corrected_features(
    base_matrix: Path,
    output: Path,
    data_dir: Path | None = None,
) -> dict[str, int]:
    """Write a matrix with corrected monthly and MODIS-derived columns.

    Rows absent from Census geometry, such as NASS ``*998`` combined reporting
    units, are preserved unchanged. All other columns and their order remain
    identical to the archived matrix.
    """
    if base_matrix.resolve() == output.resolve():
        raise ValueError("Output must not overwrite the archived base matrix")

    source_dir = data_dir or get_config().data_dir
    wide = _read(source_dir / "wide_extended_features.csv")
    veg = _read(source_dir / "gee_veg_indices.csv")
    corrected = wide.merge(veg, on=KEYS, how="outer", validate="one_to_one")

    base = _read(base_matrix)
    original_columns = base.columns.tolist()
    features = [
        column
        for column in corrected.columns
        if column not in KEYS and column in base.columns
    ]
    if not features:
        raise ValueError("No corrected columns overlap the base matrix")

    corrected = corrected.set_index(KEYS)
    base_index = pd.MultiIndex.from_frame(base[KEYS])
    replacement = corrected.reindex(base_index)
    matched = base_index.isin(corrected.index)
    base.loc[matched, features] = replacement.loc[matched, features].to_numpy()

    if base.columns.tolist() != original_columns:
        raise AssertionError("Column order changed while applying corrected features")
    if base.duplicated(KEYS).any():
        raise AssertionError("Duplicate FIPS-year rows in corrected matrix")

    output.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(output, index=False)
    return {
        "rows": len(base),
        "columns": len(base.columns),
        "corrected_features": len(features),
        "matched_rows": int(matched.sum()),
        "unmatched_rows_preserved": int((~matched).sum()),
    }


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, dtype={"FIPS": str, "state_fips": str})
    if "FIPS" in frame:
        frame["FIPS"] = frame["FIPS"].str.zfill(5)
    return frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=get_config().data_dir / "benchmark_matrix.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = apply_corrected_features(args.base_matrix, args.output)
    print(f"Wrote {args.output}")
    print(summary)


if __name__ == "__main__":
    main()
