#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-v3
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3: M2 vs pool+generated LTR models (scripts/eval_gen_v3.py) on holdout_v3_s0..4.
# MODELS="G=data/artifacts/ltr_gen_v1 ..." (required), TAG, EXTRA_ARGS (e.g. "--limit 3").
# Encoder predictions of the v3 queries: runs/2247400/enc_pred (casmi_validate_v3.slurm MODE=m2).
# Output: reports/ltr_gen_v3_${TAG}.json + _rows.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODELS:?set MODELS}" "${TAG:?set TAG}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
EP="$ROOT/runs/2247400/enc_pred"
H=""; TR=""
for s in 0 1 2 3 4; do
  H="$H data/artifacts/holdout_v3_s${s}"
  TR="$TR data/artifacts/holdout_v2h_s${s}"
done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS"
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_gen_v3.py --holdouts $H --train-holdouts $TR \
  --enc-pred "$EP"/s0.parquet "$EP"/s1.parquet "$EP"/s2.parquet "$EP"/s3.parquet "$EP"/s4.parquet \
  --models $MODELS --workers "${SLURM_CPUS_PER_TASK:-8}" --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
