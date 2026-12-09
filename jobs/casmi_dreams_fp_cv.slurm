#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dfp-cv
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Does the fine-tuned DreaMS fingerprint predictor add to the production ranker? MODEL (required): a dir of
# scripts/train_dreams_fp.py. (1) predictions for the v3.1 and v2h holdout queries (CPU), (2) candidate features
# dfp_* for the two production exports, (3) augmented exports, (4) out-of-fold CV (P1 config) with production features
# + dfp_*, paired against reports/lessons/prod_P1_mix_r500.json. DROP (optional): features left out (e.g. the own
# encoder's enc_cos,enc_tani,enc_cos_rel,enc_tani_rel, to read DreaMS as a replacement instead of an addition).
# Writes runs/$ID/* and reports/lessons/dfpcv_${TAG}_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
R="$ROOT/runs/$ID"
: "${MODEL:?set MODEL}"
TAG=${TAG:-add}
mkdir -p "$R"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32} WANDB_MODE=disabled
export MPLCONFIGDIR="/tmp/$USER-$ID/mpl" NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba"
mkdir -p "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL tag=$TAG drop=${DROP:-none}"
.venv/bin/python -m pytest -q tests/test_dreams_fp.py
HD=""; HV=""
for s in 0 1 2 3 4; do
  HD="$HD data/artifacts/holdout_v31_s$s data/artifacts/holdout_v2h_s$s"
  HV="$HV v31=data/artifacts/holdout_v31_s$s v2h=data/artifacts/holdout_v2h_s$s"
done
PRED=${PRED:-$R/dfp}
# shellcheck disable=SC2086
PYTHONPATH="$ROOT/external_code/DreaMS-main:$ROOT/pydeps" "$ROOT/dreams-venv/bin/python" scripts/dreams_fp_predict.py \
  --model "$MODEL" --holdouts $HD --out "$PRED" --device cpu
# shellcheck disable=SC2086
.venv/bin/python scripts/dreams_fp_feats.py --pred "$PRED" --holdouts $HV \
  --topn "v31=$ROOT/runs/2248346/topn" "v2h=$ROOT/runs/2248731/topn" --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --out "$R/dfp_side.parquet"
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
for V in v2h=2248731 v31=2248346; do
  .venv/bin/python scripts/augment_export.py --topn "$ROOT/runs/${V#*=}/topn" --side "$R/dfp_side.parquet" \
    --variant "${V%=*}" --on seed,molecule_id,smiles --out "$R/${V%=*}/topn" --features-in "$F" --features-out "$R/features.json"
done
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$R/v2h/topn" v31="$R/v31/topn" --model-features "$R/features.json" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" --rounds 500 --ref reports/lessons/prod_P1_mix_r500.json \
  ${DROP:+--drop "$DROP"} --out "reports/lessons/dfpcv_${TAG}_$ID.json" \
  --dump-scores "$R/oof.parquet" --dump-cols dfp_cos,dfp_tani,enc_cos,enc_tani
echo "fin=$(date -Is)"
