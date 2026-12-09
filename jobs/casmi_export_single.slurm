#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-export-single
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Partial re-export (only the single-mode molecules) of a production export, in a CLEAN worktree of REF, with the
# same base model / encoder predictions / dump columns as runs/2248731 (v2h) and runs/2248346 (v3.1), so that
# ltr_union_cv.py --replace splices it over the full export. VAR=v2h|v31 (required); SINGLE= empty (switch off:
# control) or an int (CASMI_SELECT_SINGLE_TOTAL, casmi.select). Output: runs/$ID/topn (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${VAR:?set VAR=v2h|v31}"
REF=${REF:-HEAD}
WT="$ROOT/clean_wt_$ID"
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
git worktree add --detach "$WT" "$REF" >/dev/null 2>&1
for p in "$ROOT"/data/*; do
  n=$(basename "$p")
  [ "$n" = external ] || [ -e "$WT/data/$n" ] || ln -s "$p" "$WT/data/$n"
done
cd "$WT"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export TMPDIR=/tmp/casmi_clean_$ID NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR"
unset CASMI_SELECT
if [ -n "${SINGLE:-}" ]; then export CASMI_SELECT_SINGLE_TOTAL="$SINGLE"; else unset CASMI_SELECT_SINGLE_TOTAL; fi
if [ "$VAR" = v2h ]; then
  HP=data/artifacts/holdout_v2h_s; EP=data/artifacts/enc_pred_2247113; SRC="$ROOT/runs/2248731/topn"
else
  HP=data/artifacts/holdout_v31_s; EP="$ROOT/runs/2247525/enc_pred"; SRC="$ROOT/runs/2248346/topn"
fi
COLS=$(grep -o '"dump_cols": "[^"]*"' "$SRC/meta.json" | cut -d'"' -f4)
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) var=$VAR single=${SINGLE:-off}"
"$ROOT/code/.venv/bin/python" scripts/export_topn_v31.py \
  --holdouts ${HP}0 ${HP}1 ${HP}2 ${HP}3 ${HP}4 --enc-pred $EP/s0.parquet $EP/s1.parquet $EP/s2.parquet \
  $EP/s3.parquet $EP/s4.parquet --model "selG=$ROOT/code/data/artifacts/ltr_gen_sel_v1_pop_top100" --n 2400 \
  --select 500,800,1 --only-single-mode --dump-cols "$COLS" --workers "${SLURM_CPUS_PER_TASK:-8}" --out "$OUT/topn"
echo "fin=$(date -Is)"
