#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-export-topn
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Top-N candidates of a base LTR on harness v3.1 with spectra and identities (scripts/export_topn_v31.py), the input
# of external scorers and of the offline fusion. MODEL="name=dir" (required), SEEDS (default "0 1 2"; s3/s4 are the
# reserved confirmation seeds), EP (encoder predictions dir), EXTRA_ARGS. Output: runs/$ID/topn (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODEL:?set MODEL}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H ${HPREFIX:-data/artifacts/holdout_v31_s}${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL seeds=${SEEDS:-0 1 2}"
# shellcheck disable=SC2086
.venv/bin/python scripts/export_topn_v31.py --holdouts $H --enc-pred $E --model "$MODEL" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$ROOT/runs/$SLURM_JOB_ID/topn" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
