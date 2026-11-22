#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-ltr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 10: encoder predictions on the 5 holdout seeds (CPU), enc_* features added to the Task-3 LTR dataset
# without recomputing frames, then OOF LambdaRank: M1 (control, must match Task 5), M2, M2-coco, M2-std.
# Env: ENC_MODEL (required: encoder dir with encoder.pt + encoder.json, e.g. runs/<train job>/encoder/best),
#      DATA (default data/artifacts/ltr_data_2247098, the Task-3 dataset without enc_*).
# Outputs: data/artifacts/enc_pred_$ID/, data/artifacts/ltr_data_enc_$ID/, reports/ltr_oof_<tag>_job$ID[_rr].json,
# runs/$ID/ltr_enc (M2 trained on all groups). Never overwrites an artifact dir.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
ENC_MODEL=${ENC_MODEL:?set ENC_MODEL to the trained encoder dir}
DATA=${DATA:-data/artifacts/ltr_data_2247098}
PRED_DEST="data/artifacts/enc_pred_${ID}"
DATA_DEST="data/artifacts/ltr_data_enc_${ID}"
[ -s "$ENC_MODEL/encoder.pt" ] && [ -s "$ENC_MODEL/encoder.json" ] || { echo "no encoder in $ENC_MODEL" >&2; exit 1; }
[ -s "$DATA/recall.json" ] || { echo "missing $DATA/recall.json" >&2; exit 1; }
for D in "$PRED_DEST" "$DATA_DEST"; do [ ! -e "$D" ] || { echo "$D already exists" >&2; exit 1; }; done
THREADS=${SLURM_CPUS_PER_TASK:-32}
export OMP_NUM_THREADS="$THREADS"
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT/enc_pred"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$ENC_MODEL data=$DATA"

# v2 and v2h queries are identical: one prediction per seed serves both variants.
for s in 0 1 2 3 4; do
  [ -s "data/artifacts/holdout_v2_s${s}/queries.parquet" ] || { echo "missing holdout_v2_s${s}" >&2; exit 1; }
  .venv/bin/python scripts/predict_encoder.py --model "$ENC_MODEL" --device cpu \
    --queries "data/artifacts/holdout_v2_s${s}/queries.parquet" --out "$OUT/enc_pred/s${s}.parquet"
done
mkdir -- "$PRED_DEST"
cp -- "$OUT"/enc_pred/*.parquet "$PRED_DEST"/

.venv/bin/python scripts/build_ltr_dataset.py --data "$DATA" --enc-pred "$PRED_DEST"/s*.parquet --out "$DATA_DEST" \
  | tee "$OUT/build_enc.txt"
K=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['K'])" "$DATA_DEST/recall.json")
echo "K=$K"

run() {  # tag, train variant, features, extra args
  local tag=$1 var=$2 feats=$3; shift 3
  .venv/bin/python scripts/train_ltr.py --data "$DATA_DEST" --k "$K" --train-variant "$var" --features "$feats" \
    --tag "${tag}_job${ID}" --threads "$THREADS" "$@" | tee "$OUT/${tag}.txt"
}
run M1 honest base
run M2 honest base,enc --final "$OUT/ltr_enc"
run M2-coco honest base,enc,-in_coconut
run M2-std std base,enc
echo "fin=$(date -Is)"
