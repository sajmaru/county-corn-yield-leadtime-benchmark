#!/bin/zsh
# Canonical Workstream 6 full benchmark run.
# Runs model comparison + ablation, three-model six-date lead-time,
# feature-cap sensitivity, historical baselines, uncertainty/effects,
# and significance tests -- in that dependency order -- against the
# corrected canonical benchmark matrix. Logs each stage separately so
# progress and failures are easy to locate.
#
# NOTE: do not name the exit-status variable "status" -- zsh reserves
# that as a read-only alias for $?, and assigning to it aborts the
# script right after each stage completes successfully. Use
# "stage_status" instead (this bit us during the 2026-10-25 run).

set -o pipefail
cd "$(dirname "$0")/.."

LOG_DIR="run_logs/canonical_run_$(date +%Y%m%d)"
mkdir -p "$LOG_DIR"

echo "=== Stage 1/6: model comparison + ablation ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_paper_tables \
    2>&1 | tee "$LOG_DIR/01_paper_tables.log"
stage_status=$?
echo "Stage 1 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== Stage 2/6: three-model six-date lead-time + figures ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_leadtime_paper \
    2>&1 | tee "$LOG_DIR/02_leadtime_paper.log"
stage_status=$?
echo "Stage 2 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== Stage 3/6: feature-cap sensitivity (40/65/81/100) ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_feature_cap_sensitivity \
    2>&1 | tee "$LOG_DIR/03_feature_cap_sensitivity.log"
stage_status=$?
echo "Stage 3 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== Stage 4/6: historical WF baselines (refresh) ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_wf_baselines \
    2>&1 | tee "$LOG_DIR/04_wf_baselines.log"
stage_status=$?
echo "Stage 4 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== Stage 5/6: year-cluster uncertainty + adjacent-date effects ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_uncertainty \
    2>&1 | tee "$LOG_DIR/05_uncertainty.log"
stage_status=$?
echo "Stage 5 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== Stage 6/6: paired significance tests ===" | tee -a "$LOG_DIR/00_overall.log"
python3 -m reproducible_benchmark.scripts.run_significance_tests \
    2>&1 | tee "$LOG_DIR/06_significance_tests.log"
stage_status=$?
echo "Stage 6 exit status: $stage_status" | tee -a "$LOG_DIR/00_overall.log"
if [ $stage_status -ne 0 ]; then exit $stage_status; fi

echo "=== CANONICAL RUN COMPLETE ===" | tee -a "$LOG_DIR/00_overall.log"
