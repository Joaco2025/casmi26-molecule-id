#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-timing-gen
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Kaggle-like timing (4 CPUs / 30 GB) of infer.py --local with an ltr_gen model dir on the visible test:
# LTR_GEN (required, e.g. data/artifacts/ltr_gen_sel_v1_pop_top100), RUNARGS (extra infer.py flags), INFER (the infer.py
# to run, default kaggle/inference/infer.py; e.g. the one of a clean worktree, whose casmi/ it then imports).
# Prints seconds, the ranker rung, the selection / judge line, WARNINGs and "submission valid".
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${LTR_GEN:?set LTR_GEN}"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
unset CASMI_SELECT
INFER=${INFER:-kaggle/inference/infer.py}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git -C "$(dirname "$INFER")" rev-parse --short HEAD) ltr_gen=$LTR_GEN infer=$INFER"
# shellcheck disable=SC2086
/usr/bin/time -v .venv/bin/python "$INFER" --local --ranker ltr --workers 4 --ltr-gen "$LTR_GEN" \
  --analogs data/artifacts/analogs_kaggle --queries data/test.parquet --sample data/sample_submission.csv \
  --out "$OUT/submission_test.csv" ${RUNARGS:-} > "$OUT/timing_test.txt" 2> "$OUT/time_v.txt" || true
grep -h "^ranker=\|WARNING\|submission valid\|seconds=\|candidate selection\|generation:" "$OUT/timing_test.txt" | cut -c1-300 | head -40
grep -h "Elapsed (wall clock)\|Maximum resident" "$OUT/time_v.txt"
tail -n 3 "$OUT/time_v.txt" | cut -c1-300
echo "fin=$(date -Is)"
