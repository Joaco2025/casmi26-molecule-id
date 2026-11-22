#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-sweep-sum
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3: summary of the LTR sweep vs the base run (nested selection on folds != HOLDOUT_FOLD).
# Env: BASE (base report, default reports/fase3_sweep/ltr_oof_sw00.json), RUNS (space-separated report paths,
# default every reports/fase3_sweep/ltr_oof_*.json that is not an _rr file), OUT (default
# reports/fase3_sweep/summary_$ID.json), HOLDOUT_FOLD (default 4).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
BASE=${BASE:-reports/fase3_sweep/ltr_oof_sw00.json}
OUT=${OUT:-reports/fase3_sweep/summary_${ID}.json}
DATA=${DATA:-data/artifacts/ltr_data_enc_2247113}
if [ -z "${RUNS:-}" ]; then
  RUNS=$(find reports/fase3_sweep -maxdepth 1 -name 'ltr_oof_*.json' ! -name '*_rr.json' | sort | tr '\n' ' ')
fi
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) base=$BASE"
# shellcheck disable=SC2086
.venv/bin/python scripts/ltr_sweep_summary.py --data "$DATA" --base "$BASE" --runs $RUNS \
  --holdout-fold "${HOLDOUT_FOLD:-4}" --out "$OUT" \
  --rw-molecules "${RW_MOLS:-$ROOT/runs/diagnose_test_vs_harness/report_molecules_job2247329.parquet}" \
  --rw-prior "${RW_PRIOR:-$ROOT/runs/diagnose_test_vs_harness/prior_samples_job2247301.parquet}"
echo "fin=$(date -Is)"
