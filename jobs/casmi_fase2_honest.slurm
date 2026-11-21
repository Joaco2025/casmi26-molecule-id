#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-f2-honest
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 1: honest harness. (1) build holdout_v2h_s{0..4} (library neighbours with Tanimoto >= 0.85 of every
# class 2/2b/3 truth hidden), (2) validate analog 0/30/100 on them, (3) validate analog 0/100 on the standard
# holdout_v2_s{0..4} to get the cluster bootstrap of the standard reference. Reference numbers to reproduce on the
# standard variant (analog=100): c1 0.914 / c2 0.458 / c2b 0.485.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
STD=""; HON=""; SRC=""
for s in 0 1 2 3 4; do
  H=data/artifacts/holdout_v2_s${s}
  [ -s "$H/exclusions.json" ] || { echo "missing $H" >&2; exit 1; }
  STD="$STD $H"; HON="$HON data/artifacts/holdout_v2h_s${s}"; SRC="$SRC $H"
done

.venv/bin/python scripts/make_honest_holdouts.py --src $SRC --threshold 0.85 \
  --summary "reports/honest_holdouts_summary_job${SLURM_JOB_ID}.json" | tee "$OUT/honest_holdouts.txt"

.venv/bin/python scripts/run_validation.py --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --candidates data/artifacts/candidates.parquet --holdouts $HON \
  --analogs data/artifacts/analogs_val --tag "fase2_honest_job${SLURM_JOB_ID}" --weights \
  pop=1,coconut=0,lib=2,analog=0 pop=1,coconut=0,lib=2,analog=30 pop=1,coconut=0,lib=2,analog=100 \
  | tee "$OUT/validation_honest.txt"

.venv/bin/python scripts/run_validation.py --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --candidates data/artifacts/candidates.parquet --holdouts $STD \
  --analogs data/artifacts/analogs_val --tag "fase2_standard_job${SLURM_JOB_ID}" --weights \
  pop=1,coconut=0,lib=2,analog=0 pop=1,coconut=0,lib=2,analog=100 \
  | tee "$OUT/validation_standard.txt"

cp -- reports/validation_*_"fase2_honest_job${SLURM_JOB_ID}"*.json reports/validation_*_"fase2_standard_job${SLURM_JOB_ID}"*.json \
  "reports/honest_holdouts_summary_job${SLURM_JOB_ID}.json" "$OUT/"
echo "fin=$(date -Is)"
