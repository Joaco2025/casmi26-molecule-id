#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-infer-ice
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Reference run in yuca of the ICEBERG stage (docs/gcons_apuesta_gpu.md, step 4): infer.py --local on the visible test
# with a staged assets dir (ASSETS, default the fase3g one), the ranker on 4 workers as on Kaggle, and ICEBERG on CPU
# with the ms-pred venv (ICE_WORKERS, default 20). The stage config is kaggle/iceberg_gpu/iceberg.json with only the
# worker count changed (scores do not depend on it). Writes runs/$ID/{submission_test.csv, log.txt, ice/} and keeps
# the dump + ICEBERG scores for the parity check against the Kaggle GPU kernel.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ASSETS=${ASSETS:-kaggle/assets/v2026-11-25-fase3g-mixr500}
ICE_DS=${ICE_DS:-$ROOT/runs/2250613/iceberg_ds}
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT/ice"
ln -s "$ICE_DS/src" "$OUT/ice/src"
ln -s "$ICE_DS/ICEBERG_2.1_msg_all" "$OUT/ice/ICEBERG_2.1_msg_all"
sed "s/\"workers\": [0-9]*/\"workers\": ${ICE_WORKERS:-20}/" kaggle/iceberg_gpu/iceberg.json > "$OUT/ice/iceberg.json"
cat "$OUT/ice/iceberg.json"
export OMP_NUM_THREADS=1 NUMBA_CACHE_DIR="$OUT/numba_cache" HOME_DGL="$OUT" MPLCONFIGDIR="$OUT/mpl"
mkdir -p "$NUMBA_CACHE_DIR"
unset CASMI_SELECT
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) assets=$ASSETS"
/usr/bin/time -v .venv/bin/python kaggle/inference/infer.py --local --ranker ltr --workers 4 --assets "$ASSETS" \
  --queries data/test.parquet --sample data/sample_submission.csv --out "$OUT/submission_test.csv" \
  --iceberg "$OUT/ice" --iceberg-python "$ROOT/mspred-venv-b/bin/python" --iceberg-device cpu \
  > "$OUT/log.txt" 2> "$OUT/time_v.txt" || true
grep -h "^ranker=\|WARNING\|submission valid\|seconds=\|candidate selection\|iceberg" "$OUT/log.txt" | cut -c1-300 | head -40
grep -h "Elapsed (wall clock)\|Maximum resident" "$OUT/time_v.txt"
ls "$OUT"
echo "fin=$(date -Is)"
