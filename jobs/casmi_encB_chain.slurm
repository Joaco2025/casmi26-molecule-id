#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-encB-chain
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Bet B: the whole LTR stack re-trained on the features of another encoder (or encoder ensemble).
# PRED = dir with v2/s{0..4}.parquet encoder predictions of the holdout_v2 queries (default: ensemble s1+s2,
# data/artifacts/enc_pred_2248032). Steps, all into runs/$ID (new dirs only):
#   1 ltr_data_enc: enc_* features added to data/artifacts/ltr_data_2247098 (frames are not recomputed)
#   2 gen_std, gen_honest: pool + generated rows (build_ltr_dataset_gen.py)
#   3 frag: fragmentation features of those rows
#   4 models: OOF + final models of G / G-nopop and their frag top-100 variants (train_ltr_frag.py), TAG=encB_$ID
# EXTRA_TRAIN: extra train_ltr_frag.py flags (default "--bases pop,nopop --topn 100").
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
PRED=${PRED:-data/artifacts/enc_pred_2248032}
OUT="$ROOT/runs/$ID"
N=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$OUT"
export NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
P=""
for s in 0 1 2 3 4; do
  [ -s "$PRED/v2/s$s.parquet" ] || { echo "missing $PRED/v2/s$s.parquet" >&2; exit 1; }
  P="$P $PRED/v2/s$s.parquet"
done
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) pred=$PRED"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# shellcheck disable=SC2086
.venv/bin/python scripts/build_ltr_dataset.py --data data/artifacts/ltr_data_2247098 --enc-pred $P --out "$OUT/ltr_data_enc"
for V in std honest; do
  # shellcheck disable=SC2086
  .venv/bin/python scripts/build_ltr_dataset_gen.py --data "$OUT/ltr_data_enc" --variant "$V" --enc-pred $P \
    --workers "$N" --out "$OUT/gen_$V"
done
.venv/bin/python scripts/frag_features.py --data "$OUT/ltr_data_enc" --gen "$OUT/gen_std" "$OUT/gen_honest" \
  --workers "$N" --out "$OUT/frag"
echo "features done $(date -Is)"
export OMP_NUM_THREADS="$N"
# shellcheck disable=SC2086
.venv/bin/python scripts/train_ltr_frag.py --data "$OUT/ltr_data_enc" --gen "$OUT/gen_std" "$OUT/gen_honest" \
  --frag "$OUT/frag" --tag "encB_$ID" --threads "$N" --save-dir "$OUT/models" \
  --frag-params '{"max_cuts": 3, "ppm": 15.0, "abs_tol": 0.002}' ${EXTRA_TRAIN:---bases pop,nopop --topn 100}
ls "$OUT/models"
echo "fin=$(date -Is)"
