#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-sidecv
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Does a new per-identity candidate feature help the production ranker? Out-of-fold CV (P1: v2h + v3.1 exports, all
# classes, 500 rounds) with the production features + the columns of a side table, paired against
# reports/lessons/prod_P1_mix_r500.json (same rows, folds and seed).
# SIDE: an existing side parquet (ident + feature columns); default: build the LOTUS / COCONUT documentation table
#       (scripts/np_side_features.py). ZERO: columns whose missing value is 0. DROP: features to leave out (optional).
# Writes runs/$ID/{np_side.parquet,v2h/topn,v31/topn,features.json} and reports/lessons/sidecv_${TAG}_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
R="$ROOT/runs/$ID"
TAG=${TAG:-np}
mkdir -p "$R"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) tag=$TAG side=${SIDE:-build} drop=${DROP:-none}"
.venv/bin/python -m pytest -q tests/test_np_side_features.py
if [ -z "${SIDE:-}" ]; then
  SIDE="$R/np_side.parquet"
  .venv/bin/python scripts/np_side_features.py --lotus "$ROOT/data/external/lotus/260413_frozen_metadata.csv.gz" \
    --coconut "$ROOT/data/external/coconut_lite.csv.gz" --out "$SIDE" --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --key "${KEY:-ident}"
fi
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
for V in v2h=2248731 v31=2248346; do
  .venv/bin/python scripts/augment_export.py --topn "$ROOT/runs/${V#*=}/topn" --side "$SIDE" --out "$R/${V%=*}/topn" \
    --zero "${ZERO-lotus_org,lotus_ref,lotus_trip}" ${MASK:+--mask-where "$MASK"} --on "${KEY:-ident}" \
    --workers "${SLURM_CPUS_PER_TASK:-32}" \
    --features-in "$F" --features-out "$R/features.json"
done
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$R/v2h/topn" v31="$R/v31/topn" --model-features "$R/features.json" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" --rounds 500 --ref reports/lessons/prod_P1_mix_r500.json \
  ${DROP:+--drop "$DROP"} --out "reports/lessons/sidecv_${TAG}_$ID.json"
echo "fin=$(date -Is)"
