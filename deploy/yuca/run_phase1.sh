#!/usr/bin/env bash
# Phase-1 data pipeline end to end. Resumable: each step is skipped when its output already exists.
# Run inside tmux/screen or with nohup:  nohup deploy/yuca/run_phase1.sh > logs/phase1.log 2>&1 &
# Env knobs: WORKERS (default: nproc-2), DUCKDB_MEM (default 24GB), UPLOAD=1 to push the Kaggle dataset.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs data/artifacts
PY=.venv/bin/python
WORKERS=${WORKERS:-$(( $(nproc) > 3 ? $(nproc) - 2 : 1 ))}
DUCKDB_MEM=${DUCKDB_MEM:-24GB}
step() { echo "[$(date -u +%H:%M:%S)] $*"; }

[ -s data/train.parquet ] || { step download competition; ./scripts/download_competition.sh; }
[ -s data/external/cid_nsid.tsv.gz ] && [ -s data/external/coconut_lite.csv.gz ] || {
  step download external sources; ./scripts/download_external.sh; }
[ -s data/artifacts/library/meta.parquet ] || {
  step build library; $PY scripts/build_library.py --workers "$WORKERS"; }
[ -s data/artifacts/candidates.parquet ] || {
  step build candidate pool; $PY scripts/build_candidates.py --memory-limit "$DUCKDB_MEM" --threads "$WORKERS"; }
[ -s data/artifacts/holdout/queries.parquet ] || {
  step build holdout; $PY scripts/build_holdout.py --workers "$WORKERS"; }
step validation; $PY scripts/run_validation.py --workers "$WORKERS" --tag full
step timing check on holdout queries
$PY kaggle/inference/infer.py --local --queries data/artifacts/holdout/queries.parquet --workers 4 \
  --out data/holdout_submission.csv
if [ "${UPLOAD:-0}" = 1 ]; then
  step stage and upload kaggle dataset
  ./scripts/stage_kaggle_assets.sh
  if .venv/bin/kaggle datasets status jqnx25/casmi26-ruta3-assets >/dev/null 2>&1; then
    .venv/bin/kaggle datasets version -p kaggle/assets --dir-mode zip -m "phase1 $(git rev-parse --short HEAD 2>/dev/null || date -u +%F)"
  else
    .venv/bin/kaggle datasets create -p kaggle/assets --dir-mode zip
  fi
fi
step done
