#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-eval
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Class-3 reachability + generated candidates on one honest holdout (scripts/c3_eval.py), baseline = M2 LTR (ltr_enc,
# in-sample on these holdouts) with the phase-2 encoder predictions. SEED=0..4 selects holdout_v2h_s$SEED.
# EXTRA_ARGS is passed through (e.g. "--limit 5" for a smoke run, "--depth 3"). Output: runs/$ID/c3_s$SEED.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
SEED=${SEED:-0}
ENC_PRED=data/artifacts/enc_pred_2247113
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) seed=$SEED extra=${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python scripts/c3_eval.py --holdout "data/artifacts/holdout_v2h_s${SEED}" \
  --enc-pred $ENC_PRED/s0.parquet $ENC_PRED/s1.parquet $ENC_PRED/s2.parquet $ENC_PRED/s3.parquet $ENC_PRED/s4.parquet \
  --ltr data/artifacts/ltr_enc --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT/c3_s${SEED}.parquet" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
