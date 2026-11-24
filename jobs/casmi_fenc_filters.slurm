#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fenc-filters
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Formula-conditioned encoder, cheap filters before training (scripts/fenc_formulas.py): distinct formulas per mass
# window and inside the ranker's selection (cost), and explained intensity under the truth formula vs the other window
# formulas (signal), on harness v3.1. SEEDS (default "0 1 2"; 3 and 4 are reserved), EP (encoder predictions that
# drive the selection; default = production encoder), LIMIT (smoke). Read-only; output: runs/$ID/fenc_formulas (new).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H data/artifacts/holdout_v31_s${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) seeds=${SEEDS:-0 1 2} ep=$EP limit=${LIMIT:-0}"
# shellcheck disable=SC2086
.venv/bin/python scripts/fenc_formulas.py --holdouts $H --enc-pred $E --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --limit "${LIMIT:-0}" --out "$ROOT/runs/$ID/fenc_formulas"
echo "fin=$(date -Is)"
