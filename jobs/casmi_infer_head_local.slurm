#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-infer-head
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=36
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# infer.py --local on the visible test with the ICEBERG stage on CPU and, when HEAD_DIR is set, the head stage
# (casmi.head_stage) after it - from a CLEAN checkout of REF (default HEAD), as jobs/casmi_clean_py.slurm, so the
# code is exactly the commit's. The ranker runs on 4 workers as on Kaggle; ICEBERG on ICE_WORKERS (default 30) CPU
# workers with the ms-pred venv; the stage config is kaggle/iceberg_gpu/iceberg.json with only the worker count
# changed. ASSETS default: the 0.353 GPU assets. Writes runs/$ID/{submission_test*.csv, log.txt, ice/, dumps}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
REF=${REF:-HEAD}
ASSETS=${ASSETS:-$ROOT/code/kaggle/assets/v2026-11-27-gpu-fase3g-ice}
ICE_DS=${ICE_DS:-$ROOT/runs/2250613/iceberg_ds}
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT/ice"
# WT_REUSE (optional): an existing clean worktree already at REF (e.g. $ROOT/clean_wt_<job>), used instead of a new
# ~1,000-file checkout (Lustre file quota); the job stops if its HEAD is not REF or it has tracked changes.
if [ -n "${WT_REUSE:-}" ]; then
  WT=$(readlink -f "$WT_REUSE")
  [ "$(git -C "$WT" rev-parse HEAD)" = "$(git rev-parse "$REF")" ] || { echo "WT_REUSE $WT is not at $REF"; exit 1; }
  [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "WT_REUSE $WT has tracked changes"; exit 1; }
else
  WT="$ROOT/clean_wt_$ID"
  git worktree add --detach "$WT" "$REF" >/dev/null 2>&1
fi
for p in "$ROOT"/data/*; do
  n=$(basename "$p")
  [ "$n" = external ] || [ -e "$WT/data/$n" ] || ln -s "$p" "$WT/data/$n"
done
ln -s "$ICE_DS/src" "$OUT/ice/src"
ln -s "$ICE_DS/ICEBERG_2.1_msg_all" "$OUT/ice/ICEBERG_2.1_msg_all"
sed "s/\"workers\": [0-9]*/\"workers\": ${ICE_WORKERS:-30}/" "$WT/kaggle/iceberg_gpu/iceberg.json" > "$OUT/ice/iceberg.json"
cat "$OUT/ice/iceberg.json"
# INFER_FILE (optional): a kernel infer.py (e.g. a diagnostic copy) run instead of kaggle/inference/infer.py; it is
# copied into the worktree as kaggle/_kernel/infer.py so it imports the casmi/ of REF, exactly as on Kaggle.
INFER=kaggle/inference/infer.py
if [ -n "${INFER_FILE:-}" ]; then
  mkdir -p "$WT/kaggle/_kernel"
  cp "$(readlink -f "$INFER_FILE")" "$WT/kaggle/_kernel/infer.py"
  INFER=kaggle/_kernel/infer.py
fi
HEAD_ARG=""
[ -z "${HEAD_DIR:-}" ] || HEAD_ARG="--head $(readlink -f "$HEAD_DIR")"
cd "$WT"
export OMP_NUM_THREADS=1 NUMBA_CACHE_DIR="$OUT/numba_cache" HOME_DGL="$OUT" MPLCONFIGDIR="$OUT/mpl" TMPDIR=/tmp/casmi_head_$ID
mkdir -p "$NUMBA_CACHE_DIR" "$TMPDIR"
unset CASMI_SELECT
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) assets=$ASSETS head=${HEAD_DIR:-off} infer=$INFER worktree=$WT"
# shellcheck disable=SC2086
/usr/bin/time -v "$ROOT/code/.venv/bin/python" "$INFER" --local --ranker ltr --workers 4 --assets "$ASSETS" \
  --queries data/test.parquet --sample data/sample_submission.csv --out "$OUT/submission_test.csv" \
  --iceberg "$OUT/ice" --iceberg-python "$ROOT/mspred-venv-b/bin/python" --iceberg-device cpu $HEAD_ARG \
  > "$OUT/log.txt" 2> "$OUT/time_v.txt" || true
grep -h "^ranker=\|WARNING\|submission valid\|seconds=\|candidate selection\|iceberg\|head stage" "$OUT/log.txt" | cut -c1-400 | head -40
grep -h "Elapsed (wall clock)\|Maximum resident" "$OUT/time_v.txt"
grep -c WARNING "$OUT/log.txt" "$OUT/time_v.txt" || true
ls "$OUT"
echo "fin=$(date -Is)"
