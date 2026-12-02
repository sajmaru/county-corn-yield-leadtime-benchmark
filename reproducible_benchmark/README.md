# USAPA Corn Yield Lead-Time Benchmark

Clean, script-based reproduction code for the paper's county-level US corn yield
forecasting benchmark.

This folder is intended to replace the exploratory notebooks as the public,
reproducible code path. The original notebooks are retained only as provenance.

## Design goals

- One clear input matrix: `USA_data/benchmark/benchmark_matrix.csv`.
- No notebook-only logic needed to reproduce paper tables and figures.
- No target leakage from same-year yield or future-year trend features.
- Shared cross-validation code for all experiments.
- Tables, figures, and logs written under `reproducible_benchmark/outputs/`
  (`tables/`, `figures/`, `logs/`).

## Main commands

```bash
python -m reproducible_benchmark.scripts.validate_inputs
python -m reproducible_benchmark.scripts.run_paper_tables
python -m reproducible_benchmark.scripts.run_leadtime
python -m reproducible_benchmark.scripts.run_leadtime_paper
python -m reproducible_benchmark.scripts.run_significance_tests
python -m reproducible_benchmark.scripts.write_results_latex
python -m reproducible_benchmark.scripts.audit_no_leakage
python -m reproducible_benchmark.scripts.write_availability_manifest
python -m reproducible_benchmark.scripts.run_wf_baselines
python -m reproducible_benchmark.scripts.run_uncertainty
python -m reproducible_benchmark.scripts.run_feature_cap_sensitivity
python -m reproducible_benchmark.scripts.run_sparse_linear
```

- `run_significance_tests.py` runs paired Wilcoxon/t-tests between
  HistGradientBoosting and the other models using the per-fold results from
  `run_paper_tables.py`.
- `write_results_latex.py` turns the model-comparison and ablation CSVs into
  paste-ready `.tex` table snippets.
- `audit_no_leakage.py` re-checks every nested feature-selection output and
  fails loudly if a forbidden or future-dated column was ever selected.

## Lead-time analysis

Issue dates use conservative retrospective observation-window gating: a June 1
experiment may use completed observations through May 31, but this benchmark
does not claim to reconstruct every product's historical publication latency.
Eventual NASS planting and silking threshold features are delayed until their
observation windows are complete. The end-of-season issue date is December 1,
with monthly environmental predictors through October and final crop condition.
The released weekly GRIDMET columns are intentionally excluded from this tabular
benchmark; the modeled temporal inputs are month-indexed columns. This avoids
implying that short weekly stress windows were evaluated when they were not.
`write_availability_manifest.py` exports the issue-date rules explicitly.

`run_leadtime.py` is the compact clean reproduction path for lead-time tables.
`run_leadtime_paper.py` is the full paper version migrated from the original
`leadtime_analysis.py`; it writes the main lead-time table, crop-report gap
table, per-fold results, row-level OOF predictions, LaTeX table, and five paper
figures.

## Row-level OOF predictions and historical baselines

Every CV path returns canonical row-level records with FIPS, year, observed and
predicted yield, residuals, protocol/fold, model, train-year bounds, feature
counts, experiment, date, and variant metadata. Lead-time and model-comparison
scripts persist these records as `leadtime_oof_predictions.csv` and
`model_comparison_oof_predictions.csv`.

`run_wf_baselines.py` evaluates previous observed yield, the previous-five-
observation mean, and a past-only linear trend under walk-forward validation.
All three use the same sample requiring five prior observations and write
`wf_historical_baseline_oof.csv`. If model-comparison OOF predictions exist, the
script also scores learned models on exactly those rows.

## Uncertainty and sensitivity

`run_uncertainty.py` resamples walk-forward test years as clusters and reports
95% percentile intervals for pooled R², RMSE, and MAE. Adjacent forecast dates
are compared on identical FIPS-year rows with paired year-cluster resampling.
July-to-August is the main comparison of interest (it was not formally registered, so it is not
called confirmatory); all other adjacent pairs are explicitly
exploratory. The script rejects missing dates, mismatched samples, and stale
matrix hashes rather than quietly comparing convenient leftovers.

Lead-time experiments now run Ridge, RF, and HGB across all six dates. The paper
figures retain HGB detail and add a WF curve comparing all three model families.
`run_feature_cap_sensitivity.py` evaluates nested HGB selection caps 40, 65, 81,
and 100, with cap-specific selection provenance.

## Sparse linear comparators (L0 and SCAD)

`run_sparse_linear.py` reruns every Ridge comparison with two sparse linear
models:

- the lead-time table: six dates, with crop reports, LOYO / walk-forward / LOSO;
- the broad-pool model comparison.

Folds, candidate pools, and nested RF/TreeSHAP top-81 selection are identical
to Ridge; only the estimator differs. Results are written to
`outputs/tables/sparse_linear/`, never over the original tables.

- **L0** (`best_subset.py`): L0-constrained least squares for every support
  size. Forward and backward warm-started paths are polished by exhaustive
  single-swap local search, then refined across neighbouring sizes. Returned
  supports are swap-optimal, not certified global optima. `tests/test_sparse_solvers.py`
  checks them against brute-force enumeration.
- **SCAD** (`scad.py`): Fan-Li SCAD paths from skglm coordinate descent with
  warm starts. The least-squares term is QR-compressed, which gives the same
  objective on `p` rather than `n` rows. The solver is checked against the
  closed-form solution under an orthonormal design.
- **Tuning** (`sparse_linear.py`, `inner_cv.py`): hyperparameters (support
  size; gamma x lambda) minimize pooled validation MSE on protocol-aware inner
  splits of each outer-training fold. Those splits are year groups with rebuilt
  histories (LOYO), rolling origin (WF), or state groups (LOSO). The chosen
  configuration is refitted on the full outer-training fold. Imputation and
  standardization are always fitted on the rows being fitted. Each fold
  records its chosen hyperparameters, inner RMSE, grid-boundary flags,
  nonzero count, and solver-convergence count as `tuning_*` columns.

Finished cells are cached under `outputs/tables/sparse_linear/jobs/` and reused
only for the same input-matrix SHA-256. Use `--no-resume` to recompute, and
`--models`, `--experiments`, `--dates`, or `--n-jobs` to run a subset. Each
finished outer fold is cached in `jobs/<cell>.folds/`, so restarts resume per
fold; `--fold-workers N` spreads unfinished folds over N processes. Watch overall
progress live
from a second terminal:

```bash
python -m reproducible_benchmark.scripts.watch_sparse_linear          # progress bar
python -m reproducible_benchmark.scripts.watch_sparse_linear --cells  # + per-cell table
```

## Important methodological correction

The exploratory code used `yield_trend` computed from the full county record as a
feature. That is useful for descriptive decomposition, but it can leak future
information in an operational forecast. The clean benchmark now rebuilds all
four target-derived history predictors inside the validation design. Each row
uses only earlier yields from its county, and a LOYO held-out year's targets are
also masked when histories are constructed for later training rows. The
adversarial 2012 mutation check lives in `tests/test_history.py` and is repeated
by `scripts/audit_no_leakage.py`.

The prediction target remains raw NASS county yield in bushels per acre
(`yield_bu_acre`). Yield anomaly is retained for interpretation and diagnostics,
not as the target of the main benchmark.

## Note on `agronomic_insights.py`

`agronomic_insights.py` is a descriptive helper used to mine county-year
relationships for the paper discussion. It is not part of the main table/figure
reproduction path, but it can be run directly:

```bash
python -m reproducible_benchmark.agronomic_insights
```

It optionally reads Census county geometry from `geo/` to attach county names
(see the root README for the download commands); without `geo/` it still runs
and just leaves the county-name column empty.
