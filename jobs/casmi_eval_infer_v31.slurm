#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-evalinfer
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3.1 through the real inference entry point (scripts/eval_infer_v31.py) for a packaged model dir.
# HPREFIX (default data/artifacts/holdout_v31_s; e.g. data/artifacts/holdout_v31np_s for the in-domain class-2 panel).
# MODEL (required: model dir with frag.json / select.json / judge.json as packaged), SEEDS (default "0 1 2"; "3 4" is
# the reserved confirmation), EP (encoder predictions dir). Output: runs/$ID/topn/molecules.parquet.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${MODEL:?set MODEL}"
EP=${EP:-$ROOT/runs/2247525/enc_pred}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/${SLURM_JOB_ID:?}/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
unset CASMI_SELECT   # the selection comes from the model's select.json, as in the kernel
H=""
E=""
for s in ${SEEDS:-0 1 2}; do H="$H ${HPREFIX:-data/artifacts/holdout_v31_s}${s}"; E="$E $EP/s${s}.parquet"; done
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL seeds=${SEEDS:-0 1 2}"
# shellcheck disable=SC2086
.venv/bin/python scripts/eval_infer_v31.py --holdouts $H --enc-pred $E --model "$MODEL" \
  --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$ROOT/runs/$SLURM_JOB_ID/topn"
echo "fin=$(date -Is)"
