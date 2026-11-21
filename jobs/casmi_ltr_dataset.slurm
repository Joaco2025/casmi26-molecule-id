#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-data
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 3: LTR training rows (top-1000 rule-ranked candidates per holdout molecule, identity labels) and
# recall@K for the standard (holdout_v2_s0..4) and honest (holdout_v2h_s0..4) variants, rule weights
# pop=1,coconut=0,lib=2,analog=100, tau 0.8, analogs_val. Output: runs/$ID/ltr_data/ -> data/artifacts/ltr_data_$ID/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DEST="data/artifacts/ltr_data_${ID}"
[ ! -e "$DEST" ] || { echo "$DEST already exists" >&2; exit 1; }
OUT="$ROOT/runs/$ID/ltr_data"
mkdir -p "$OUT"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
STD=""; HON=""
for s in 0 1 2 3 4; do
  [ -s "data/artifacts/holdout_v2_s${s}/exclusions.json" ] || { echo "missing holdout_v2_s${s}" >&2; exit 1; }
  [ -s "data/artifacts/holdout_v2h_s${s}/exclusions.json" ] || { echo "missing holdout_v2h_s${s}" >&2; exit 1; }
  STD="$STD data/artifacts/holdout_v2_s${s}"; HON="$HON data/artifacts/holdout_v2h_s${s}"
done

for V in std honest; do
  if [ "$V" = std ]; then H=$STD; else H=$HON; fi
  .venv/bin/python scripts/build_ltr_dataset.py --holdouts $H --variant-tag "$V" --k-max 1000 \
    --workers "${SLURM_CPUS_PER_TASK:-16}" --candidates data/artifacts/candidates.parquet \
    --analogs data/artifacts/analogs_val --weights pop=1,coconut=0,lib=2,analog=100 --tau 0.8 --out "$OUT" \
    | tee "$OUT/build_${V}.txt"
done

mkdir -- "$DEST"
cp -- "$OUT"/* "$DEST"/
du -sh "$DEST"
echo "fin=$(date -Is)"
