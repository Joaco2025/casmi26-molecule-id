#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fragv31-sel
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Same as casmi_frag_eval_v31.slurm (scripts/eval_frag_v31.py) but on a chosen set of holdout seeds: SEEDS, default
# "0 1 2" (selection seeds of the portfolio session; holdout_v31_s3 and s4 are reserved for the final confirmation).
# MODELS (required), TAG (required), EP (encoder predictions dir with s<seed>.parquet), EXTRA_ARGS.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODELS:?set MODELS}" "${TAG:?set TAG}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/$SLURM_JOB_ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
[ ! -e "reports/frag_v31_${TAG}.json" ] || { echo "reports/frag_v31_${TAG}.json exists" >&2; exit 1; }
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS ep=$EP seeds=${SEEDS:-0 1 2}"
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_frag_v31.py --holdouts $H --enc-pred $E \
  --models $MODELS --workers "${SLURM_CPUS_PER_TASK:-8}" --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
