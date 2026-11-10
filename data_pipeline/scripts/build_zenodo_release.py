"""Build a verified Zenodo data-release bundle from the canonical matrix.

This script packages existing, final data. It does not rerun feature extraction
or any forecasting experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import pandas as pd

from data_pipeline.data_dictionary import build_data_dictionary

RELEASE_FILES = (
    "benchmark_matrix.parquet",
    "benchmark_matrix.csv",
    "benchmark_matrix_dictionary.csv",
    "benchmark_matrix_build_report.csv",
    "source_provenance.csv",
    "README_DATA.md",
    "LICENSE",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--build-report-template", type=Path, required=True)
    parser.add_argument("--license", type=Path, required=True)
    return parser.parse_args()


def write_readme(output: Path, *, rows: int, columns: int, matrix_hash: str) -> None:
    output.write_text(
        f"""# County-Level US Corn Yield Lead-Time Forecasting Benchmark — Data Release

County-level modeling matrix for benchmarking in-season corn yield forecasts
across the US Corn Belt, assembled entirely from public data products.

If you use this dataset, please cite **both** the paper and this data archive
(see *Citation* below).

---

## Files in this release

| File | Description |
|---|---|
| `benchmark_matrix.parquet` | **Primary file.** Full modeling matrix, columnar Parquet (zstd), preserves dtypes, fast to load. |
| `benchmark_matrix.csv` | Same canonical data as a plain CSV, for tools without Parquet support. |
| `benchmark_matrix_dictionary.csv` | Data dictionary: column name, feature group, source, timing, and notes. |
| `benchmark_matrix_build_report.csv` | Source checkpoints used when assembling the canonical matrix. |
| `source_provenance.csv` | Upstream public data products, asset/API IDs, native resolution, and aggregation method. |
| `MANIFEST.txt` | File sizes and SHA-256 checksums for integrity verification. |

Verify integrity after download:

```bash
sha256sum -c <(grep -A100 'SHA-256' MANIFEST.txt | tail -n +2)
```

---

## What the matrix contains

- **Rows:** {rows:,} county-year records
- **Columns:** {columns:,}
- **Spatial unit:** US county, identified by 5-digit `FIPS`
- **Temporal range:** 2000–2025
- **Study region:** 12 Corn Belt states (IL, IN, IA, KS, MI, MN, MO, NE, ND, OH, SD, WI)
- **Reporting units:** 1,009 counties with reported corn yield
- **Canonical CSV SHA-256:** `{matrix_hash}`

### Prediction target

- `yield_bu_acre` — raw USDA NASS county corn grain yield (bushels/acre).

### Feature groups

Monthly and weekly weather (GRIDMET), heat stress (GDD/KDD/EDD), drought
(GRIDMET drought: SPEI/SPI/PDSI), satellite vegetation and land-surface
indices (MODIS NDVI/EVI/NDWI/GCI/LAI/FPAR/LST), multi-depth soil (POLARIS,
OpenLandMap), irrigation fraction (LGRIP30), geography (Census, SRTM), USDA
NASS crop progress/condition, and lagged historical yield. See
`benchmark_matrix_dictionary.csv` and `source_provenance.csv` for the full
column-by-column list.

> **Crop masking:** MODIS vegetation, LAI/FPAR, and LST features are
> aggregated over each county using a **prior-year (Y−1) USDA CDL corn mask**
> (2008 CDL fallback for years before 2008), so no same-year land-cover
> information enters the features. Weather, heat, and drought variables are
> county means over the full county polygon and are not crop-masked.

---

## Relationship to the paper

This bundle is the canonical matrix used for the paper's final analysis:
{rows:,} county-years, {columns:,} columns, 1,009 reporting counties, and the
2000–2025 study period. The reproduction loader
(`reproducible_benchmark/data.py`) reads this matrix directly. No additional
row filtering is required to reproduce the paper's analysis sample.

### Leakage note

`yield_trend` and `yield_anomaly` are **full-record** descriptive columns.
They are useful for anomaly and drought analyses, but must **not** be used as
forecast inputs. The reproduction code instead builds a past-only trend
(`yield_trend_past`) from prior years for each row. It explicitly blacklists
`yield_trend`, `yield_anomaly`, `anomaly_lag1`, and `anomaly_lag_std3` from
every model candidate pool. Treat the full-record trend and anomaly columns as
diagnostics, not predictors.

---

## Quick start

```python
import pandas as pd

df = pd.read_parquet("benchmark_matrix.parquet")
df["FIPS"] = df["FIPS"].astype(str).str.zfill(5)
print(df.shape)  # ({rows}, {columns})
```

The associated code repository contains the lead-time, uncertainty, historical
baseline, feature-cap, and tabular and temporal model experiments:

https://github.com/sajmaru/county-corn-yield-leadtime-benchmark

---

## License

This dataset is released under the **Creative Commons Attribution 4.0
International (CC BY 4.0)** license. The underlying public source products
remain subject to their individual terms. This release distributes derived,
county-aggregated features rather than raw upstream rasters.

---

## Citation

Please cite the data archive, the code, and the paper.

> **Data:** Maru, S., Kotecha, R., & Maniar, P. (2026). *County-Level US Corn
> Yield Lead-Time Forecasting Benchmark (Corn Belt, 2000–2025)* [Dataset].
> Zenodo. https://doi.org/10.5281/zenodo.24117954
>
> **Code:** Maru, S., Kotecha, R., & Maniar, P. (2026). *County-Level US Corn
> Yield Lead-Time Forecasting: Framework, Experiments, and Reproducible
> Benchmark* [Software]. Zenodo. https://doi.org/10.5281/zenodo.22190345
""",
        encoding="utf-8",
    )


def write_manifest(output: Path) -> None:
    lines = [
        "US Corn Yield Lead-Time Benchmark - data release manifest",
        "============================================================",
        "",
        "file                                            size",
        "----------------------------------------------------",
    ]
    for name in RELEASE_FILES:
        path = output / name
        lines.append(f"{name:<44}{path.stat().st_size / 1024 / 1024:8.1f} MB")
    lines.extend(("", "SHA-256 checksums", "----------------------------------------------------"))
    lines.extend(f"{sha256(output / name)}  {name}" for name in RELEASE_FILES)
    (output / "MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    matrix = args.matrix.resolve()
    output = args.output.resolve()
    if not matrix.is_file():
        raise FileNotFoundError(f"Canonical matrix not found: {matrix}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    csv_path = output / "benchmark_matrix.csv"
    shutil.copyfile(matrix, csv_path)
    matrix_hash = sha256(csv_path)
    dataframe = pd.read_csv(matrix)
    dataframe.to_parquet(output / "benchmark_matrix.parquet", index=False, compression="zstd")
    build_data_dictionary(matrix).to_csv(output / "benchmark_matrix_dictionary.csv", index=False)

    report = pd.read_csv(args.build_report_template)
    if "message" in report:
        report["message"] = "See source_provenance.csv and MANIFEST.txt."
    report.to_csv(output / "benchmark_matrix_build_report.csv", index=False)
    shutil.copyfile(args.provenance, output / "source_provenance.csv")
    shutil.copyfile(args.license, output / "LICENSE")
    write_readme(output / "README_DATA.md", rows=len(dataframe), columns=len(dataframe.columns), matrix_hash=matrix_hash)
    write_manifest(output)
    print(f"Wrote verified release bundle: {output}")
    print(f"Canonical CSV SHA-256: {matrix_hash}")


if __name__ == "__main__":
    main()
