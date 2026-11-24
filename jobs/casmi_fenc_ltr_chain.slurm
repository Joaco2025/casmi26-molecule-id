#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fenc-ltr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=220G
#SBATCH --time=05:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Measurement (b), training half: the ranker of the 0.320 base re-trained with other encoder columns, everything else
# equal (rows, generated candidates and fragment features of the base chain BASE, default runs/2248137).
# NAME (required, tag), MODE (replace|add, default replace), PLAIN (optional: dir with s<seed>.parquet of the
# holdout_v2 queries from a plain encoder -> enc_*), FENC_MODEL (optional: fencoder dir -> predictions per
# (molecule, formula) of the training rows, then enc_* (replace) or fenc_* (add)).
# The rewritten dataset (~0.6 GB) and the predictions live in node-local scratch; results on Lustre: runs/$ID/models
# (LightGBM models, small) and reports/ltr_frag_fenc_<NAME>_<ID>{,_rr}.json (out-of-fold v2 / v2h, with c2 popular).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${NAME:?set NAME}"
MODE=${MODE:-replace}
BASE=${BASE:-$ROOT/runs/2248137}
K=${K:-800}
N=${SLURM_CPUS_PER_TASK:-8}
[ -n "${PLAIN:-}${FENC_MODEL:-}" ] || { echo "set PLAIN and/or FENC_MODEL" >&2; exit 1; }
SCR=""
for base in "${SLURM_TMPDIR:-}" "/scratch/$USER" "/tmp/$USER"; do
  [ -n "$base" ] && mkdir -p "$base/fenc_$ID" 2>/dev/null && { SCR="$base/fenc_$ID"; break; }
done
[ -n "$SCR" ] || { SCR="$ROOT/runs/$ID/scratch"; mkdir -p "$SCR"; }
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR" "$ROOT/runs/$ID"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) name=$NAME mode=$MODE plain=${PLAIN:-none} fenc_model=${FENC_MODEL:-none} base=$BASE k=$K scratch=$SCR"
GEN="$BASE/gen_std $BASE/gen_honest"
ARGS=""
if [ -n "${FENC_MODEL:-}" ]; then
  for d in ${FENC_MODEL//,/ }; do [ -s "$d/fencoder.pt" ] || { echo "no fencoder in $d" >&2; exit 1; }; done
  export OMP_NUM_THREADS=1
  # shellcheck disable=SC2086
  .venv/bin/python scripts/fenc_ltr_dataset.py --data "$BASE/ltr_data_enc" --gen $GEN --k "$K" --workers "$N" \
    --pairs-out "$SCR/pairs_v2.parquet"
  export OMP_NUM_THREADS="$N"
  H=""
  for s in 0 1 2 3 4; do H="$H data/artifacts/holdout_v2_s${s}"; done
  # shellcheck disable=SC2086
  .venv/bin/python scripts/predict_fenc.py --model ${FENC_MODEL//,/ } --holdouts $H --pairs "$SCR/pairs_v2.parquet" \
    --out "$SCR/pred_v2"
  ARGS="--fenc $SCR/pred_v2"
  echo "fenc predictions done $(date -Is)"
fi
[ -z "${PLAIN:-}" ] || ARGS="$ARGS --plain $PLAIN"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# shellcheck disable=SC2086
.venv/bin/python scripts/fenc_ltr_dataset.py --data "$BASE/ltr_data_enc" --gen $GEN --k "$K" --workers "$N" \
  --mode "$MODE" $ARGS --out "$SCR/ds"
echo "dataset done $(date -Is)"; du -sh "$SCR"
export OMP_NUM_THREADS="$N"
TRAIN=scripts/train_ltr_frag.py
[ "$MODE" != add ] || TRAIN=scripts/train_ltr_fenc.py
.venv/bin/python "$TRAIN" --data "$SCR/ds/data" --gen "$SCR/ds/gen_std" "$SCR/ds/gen_honest" --frag "$BASE/frag" \
  --k "$K" --tag "fenc_${NAME}_$ID" --threads "$N" --save-dir "$ROOT/runs/$ID/models" \
  --frag-params '{"max_cuts": 3, "ppm": 15.0, "abs_tol": 0.002}' --bases pop --topn 100
for d in "$ROOT/runs/$ID"/models/*/; do
  printf '{"name": "%s", "mode": "%s", "plain": "%s", "fenc_model": "%s", "base_chain": "%s", "k": %s}\n' \
    "$NAME" "$MODE" "${PLAIN:-}" "${FENC_MODEL:-}" "$BASE" "$K" > "${d}fenc.json"
done
ls "$ROOT/runs/$ID/models"
echo "fin=$(date -Is)"
