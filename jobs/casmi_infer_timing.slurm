#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-infer-timing
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Kaggle-like timing on 4 CPUs / 30 GB: infer.py --local --ranker ltr (cascade ltr_enc -> ltr -> rule) on the visible
# test and on holdout_v2_s0. Prints seconds, max_rss (parent and children) and the ranker rung used (log line ranker=...).
# Needs data/artifacts/{encoder,ltr_enc} (else the cascade falls back, with a WARNING).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
for f in data/test.parquet data/sample_submission.csv data/artifacts/holdout_v2_s0/queries.parquet; do
  [ -s "$f" ] || { echo "missing $f" >&2; exit 1; }
done
ls data/artifacts/encoder data/artifacts/ltr_enc || echo "WARNING: encoder/ltr_enc absent: expect a fallback"
echo "== visible test =="
$PY kaggle/inference/infer.py --local --ranker ltr --workers 4 --analogs data/artifacts/analogs_kaggle --queries data/test.parquet \
  --sample data/sample_submission.csv --out "$OUT/submission_test.csv" 2>&1 | tee "$OUT/timing_test.txt"
echo "== holdout_v2_s0 =="
$PY kaggle/inference/infer.py --local --ranker ltr --workers 4 --analogs data/artifacts/analogs_kaggle --queries data/artifacts/holdout_v2_s0/queries.parquet \
  --out "$OUT/submission_holdout_s0.csv" 2>&1 | tee "$OUT/timing_holdout_s0.txt"
grep -h "^ranker=\|WARNING\|submission valid\|seconds=" "$OUT"/timing_*.txt
echo "fin=$(date -Is)"
