#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-libhit-full
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Lib-only audit, retraining experiment on full data: the production recipe (train-mix-r500, job 2248856: v2h + v3.1
# exports, all classes, 500 rounds, like ltr_gen_sel_v1_pop_top100, prior {"prefix":"none"}) with the non-truth rows
# with a library hit of cosine >= 0.8 of v2h:c2b and v31:c2q dropped from training; then infer.py --local on the
# visible test with 4 workers and scripts/visible_check.py. Model -> data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone_libhitdrop_$ID
# (new dir, measurement only, not for packaging); submission -> runs/$ID/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID"
MODEL="data/artifacts/ltr_gen_sel_v2_mix_r500_pfxnone_libhitdrop_$ID"
mkdir -p "$OUT"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) model=$MODEL"
OMP_NUM_THREADS=16 .venv/bin/python scripts/train_ltr_from_exports.py --topn v2h="$ROOT/runs/2248731/topn" \
  v31="$ROOT/runs/2248346/topn" --like data/artifacts/ltr_gen_sel_v1_pop_top100 --rounds 500 --threads 16 \
  --prior '{"prefix":"none"}' --drop-libhit-decoys v2h:c2b,v31:c2q --decoy-min-cos 0.8 --out "$MODEL"
export OMP_NUM_THREADS=1 NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
unset CASMI_SELECT CASMI_PRIOR_OVERRIDE
.venv/bin/python kaggle/inference/infer.py --local --ranker ltr --workers 4 --ltr-gen "$MODEL" \
  --analogs data/artifacts/analogs_kaggle --queries data/test.parquet --sample data/sample_submission.csv \
  --out "$OUT/submission_test.csv" > "$OUT/timing_test.txt" 2>&1 || true
grep -h "^ranker=\|WARNING\|submission valid\|seconds=\|candidate selection\|generation:" "$OUT/timing_test.txt" | cut -c1-300 | head -20
.venv/bin/python scripts/visible_check.py --labels "$ROOT/runs/diagnose_test_vs_harness/visible_test_labels.parquet" \
  --sub "$OUT/submission_test.csv" --show 0 | tail -1
echo "fin=$(date -Is)"
