#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-gen-data
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3, de novo generator: training set (scripts/build_generator_data.py). Structures from the candidate pool
# (PubChem ∪ COCONUT ∪ train) minus every class 2/2b/3 truth of holdout_v2_s0..4 and their Tanimoto >= 0.85
# neighbours; noise calibration from the class 2/2b encoder predictions (enc_pred_2247113).
# Env: TARGET (rows, default 6000000), EXTRA_ARGS (e.g. "--limit-groups 2" for a smoke run).
# Output: runs/$ID/gendata/ (tokens/fps/formula .npy, vocab.json, calib.npz, meta.json; shards/ intermediates).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID/gendata"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) target=${TARGET:-6000000} extra=${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
.venv/bin/python scripts/build_generator_data.py --target "${TARGET:-6000000}" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --out "$OUT" ${EXTRA_ARGS:-}
du -sh "$OUT" "$OUT/shards"
echo "fin=$(date -Is)"
