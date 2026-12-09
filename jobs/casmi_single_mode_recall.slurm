#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-smr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Stage diagnosis of the truths absent from the production exports' scored rows (scripts/single_mode_recall.py
# diagnose). CLASSES (default the three class-2 families). Output: runs/$ID/ (json + rows parquet), nothing else.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
export NUMBA_CACHE_DIR="$OUT/numba_cache"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python scripts/single_mode_recall.py diagnose --rec "$ROOT/runs/weak_group_anatomy_rec_2026-11-30.parquet" \
  --spec "v2h=data/artifacts/holdout_v2h_s:data/artifacts/enc_pred_2247113" \
         "v31=data/artifacts/holdout_v31_s:$ROOT/runs/2247525/enc_pred" \
  --classes "${CLASSES:-v2h:c2,v31:c2p,v31:c2q}" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --out "$OUT/diag.json" --rows-out "$OUT/diag_rows.parquet"
echo "fin=$(date -Is)"
