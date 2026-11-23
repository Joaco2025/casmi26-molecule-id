#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-judge-v31
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3.1 go/no-go of the isomer judge (scripts/eval_judge_v31.py): top-N of each base LTR re-scored by the judge.
# Env: MODELS="G=data/artifacts/ltr_gen_v1 ..." (required), JUDGES="J1=runs/X/judge/best ..." (required), TAG
# (required; reports/judge_v31_${TAG}.* must not exist), EP (encoder predictions of the v3.1 queries, default the
# production encoder's, job 2247525), SEEDS (default "0 1 2": s3 and s4 are the reserved confirmation seeds), EXTRA_ARGS (e.g. "--limit 3", "--judge-top 50").
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODELS:?set MODELS}" "${JUDGES:?set JUDGES}" "${TAG:?set TAG}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/$SLURM_JOB_ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS judges=$JUDGES tag=$TAG"
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_judge_v31.py --holdouts $H \
  --enc-pred $E \
  --models $MODELS --judge $JUDGES --workers "${SLURM_CPUS_PER_TASK:-8}" --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
