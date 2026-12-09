#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-pred
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3: encoder predictions (predict_encoder.py, CPU) for the holdout families in FAMILIES (default "v2 v2h v31"),
# seeds 0..4, with MODELS (one encoder dir, or several = ensemble mean). Output: runs/$ID/enc_pred/<fam>/s<seed>.parquet,
# copied to data/artifacts/enc_pred_$ID/<fam>/ (refuses to overwrite). Same per-file format as enc_pred_2247113.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
MODELS=${MODELS:?set MODELS to one or more encoder dirs}
FAMILIES=${FAMILIES:-v2 v2h v31}
DEST="data/artifacts/enc_pred_${ID}"
[ ! -e "$DEST" ] || { echo "$DEST already exists" >&2; exit 1; }
for M in $MODELS; do
  [ -s "$M/encoder.pt" ] && [ -s "$M/encoder.json" ] || { echo "no encoder in $M" >&2; exit 1; }
done
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
OUT="$ROOT/runs/$ID/enc_pred"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) models=$MODELS families=$FAMILIES"
for F in $FAMILIES; do
  mkdir -p "$OUT/$F"
  for s in ${SEEDS:-0 1 2 3 4}; do
    Q="data/artifacts/holdout_${F}_s${s}/queries.parquet"
    [ -s "$Q" ] || { echo "missing $Q" >&2; exit 1; }
    # shellcheck disable=SC2086
    .venv/bin/python scripts/predict_encoder.py --model $MODELS --device cpu --queries "$Q" --out "$OUT/$F/s${s}.parquet"
  done
done
mkdir -- "$DEST"
for F in $FAMILIES; do mkdir -- "$DEST/$F"; cp -- "$OUT/$F"/s*.parquet "$DEST/$F/"; done
printf '{"job": "%s", "commit": "%s", "models": "%s", "families": "%s"}\n' "$ID" "$(git rev-parse --short HEAD)" "$MODELS" "$FAMILIES" > "$DEST/meta.json"
du -sh "$DEST"
echo "fin=$(date -Is)"
