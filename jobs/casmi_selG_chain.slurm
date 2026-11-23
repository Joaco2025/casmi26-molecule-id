#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-selG-chain
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=220G
#SBATCH --time=10:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Bet G (candidate recall): the LTR stack re-trained on rows chosen by casmi.select (rule top-n ∪ COCONUT ∪ encoder
# cosine over the whole mass window) instead of the first 500 rule rows.
# SELECT (default "500,800,1"), K (default 800 = n_total), PRED (encoder predictions of the holdout_v2 queries,
# default data/artifacts/enc_pred_2247113 = production encoder), EXTRA_TRAIN (train_ltr_frag.py flags, default
# "--bases pop --topn 100"). Everything goes to runs/$ID (new dirs):
#   ltr_data (rows std/honest with the selection) -> ltr_data_enc -> gen_std/gen_honest -> frag -> models
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
SELECT=${SELECT:-500,800,1}
K=${K:-800}
PRED=${PRED:-data/artifacts/enc_pred_2247113}
OUT="$ROOT/runs/$ID"
N=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT/ltr_data"
export NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
P=""
for s in 0 1 2 3 4; do [ -s "$PRED/s$s.parquet" ] || { echo "missing $PRED/s$s.parquet" >&2; exit 1; }; P="$P $PRED/s$s.parquet"; done
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) select=$SELECT k=$K pred=$PRED"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
unset CASMI_SELECT   # the dataset builder applies the selection itself; gen/frag read its rows
for V in std honest; do
  H=""
  for s in 0 1 2 3 4; do
    if [ "$V" = std ]; then H="$H data/artifacts/holdout_v2_s${s}"; else H="$H data/artifacts/holdout_v2h_s${s}"; fi
  done
  # shellcheck disable=SC2086
  .venv/bin/python scripts/build_ltr_dataset.py --holdouts $H --variant-tag "$V" --k-max 1000 --workers "$N" \
    --candidates data/artifacts/candidates.parquet --analogs data/artifacts/analogs_val \
    --weights pop=1,coconut=0,lib=2,analog=100 --tau 0.8 --select "$SELECT" --select-enc-pred $P \
    --out "$OUT/ltr_data" | tail -n 40
  echo "rows $V done $(date -Is)"
done
# shellcheck disable=SC2086
.venv/bin/python scripts/build_ltr_dataset.py --data "$OUT/ltr_data" --enc-pred $P --out "$OUT/ltr_data_enc"
for V in std honest; do
  # shellcheck disable=SC2086
  .venv/bin/python scripts/build_ltr_dataset_gen.py --data "$OUT/ltr_data_enc" --variant "$V" --enc-pred $P --k "$K" \
    --workers "$N" --out "$OUT/gen_$V"
done
.venv/bin/python scripts/frag_features.py --data "$OUT/ltr_data_enc" --gen "$OUT/gen_std" "$OUT/gen_honest" --k "$K" \
  --workers "$N" --out "$OUT/frag"
echo "features done $(date -Is)"
export OMP_NUM_THREADS="$N"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_ltr_frag.py --data "$OUT/ltr_data_enc" --gen "$OUT/gen_std" "$OUT/gen_honest" \
  --frag "$OUT/frag" --k "$K" --tag "selG_$ID" --threads "$N" --save-dir "$OUT/models" \
  --frag-params '{"max_cuts": 3, "ppm": 15.0, "abs_tol": 0.002}' ${EXTRA_TRAIN:---bases pop --topn 100}
for d in "$OUT"/models/*/; do
  printf '{"select": "%s", "k": %s, "enc_pred": "%s"}\n' "$SELECT" "$K" "$PRED" > "${d}select.json"
  [ ! -d "${d}topn_ranker" ] || cp -- "${d}select.json" "${d}topn_ranker/select.json"
done
ls "$OUT/models"
echo "fin=$(date -Is)"
