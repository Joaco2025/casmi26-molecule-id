#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-judge-score
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Judge scores of an exported top-N (scripts/judge_score.py). TOPN (required), JUDGES="name=dir ..." (required),
# EXTRA_ARGS (e.g. "--top 60"). Output: runs/$ID/judge/scores.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TOPN:?set TOPN}" "${JUDGES:?set JUDGES}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN judges=$JUDGES"
# shellcheck disable=SC2086
.venv/bin/python scripts/judge_score.py --topn "$TOPN" --judge $JUDGES --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --out "$ROOT/runs/$SLURM_JOB_ID/judge/scores.parquet" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
