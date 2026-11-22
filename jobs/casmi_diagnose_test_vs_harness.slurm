#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-diag-test
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Test-vs-harness diagnostic (scripts/diagnose_test_vs_harness.py). STEP selects the stage:
#   STEP=describe   visible test / holdouts / train comparison + byte-match of the visible test against train
#   STEP=features   label-free per-molecule features; HOLDOUTS="data/artifacts/holdout_v2_s0 ..." or empty for the
#                   visible test (needs OUT_DIR/visible_test_labels.parquet from describe for the leave-structure-out run)
#   STEP=prior      popularity prior / nearest-library-neighbour by stratum (with vs without public spectra)
#   STEP=report     joins everything (FEATURES, PRIOR, DESCRIBE paths)
# Outputs go to OUT_DIR (default runs/diagnose_test_vs_harness, shared by the stages).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
OUT_DIR=${OUT_DIR:-$ROOT/runs/diagnose_test_vs_harness}
mkdir -p "$OUT_DIR"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) step=${STEP:?}"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-16}
case "$STEP" in
  describe)
    $PY scripts/diagnose_test_vs_harness.py describe --holdouts ${HOLDOUTS:?} --out-dir "$OUT_DIR" --tag "job$SLURM_JOB_ID" ;;
  features)
    # shellcheck disable=SC2086
    $PY scripts/diagnose_test_vs_harness.py features --holdouts ${HOLDOUTS:-} --workers "$W" \
      --max-per-class "${MAX_PER_CLASS:-0}" --out-dir "$OUT_DIR" --tag "${TAG:-job$SLURM_JOB_ID}" ;;
  prior)
    $PY scripts/diagnose_test_vs_harness.py prior --n-prior "${N_PRIOR:-3000}" --n-tani "${N_TANI:-1000}" \
      --out-dir "$OUT_DIR" --tag "job$SLURM_JOB_ID" ;;
  report)
    # shellcheck disable=SC2086
    $PY scripts/diagnose_test_vs_harness.py report --features ${FEATURES:?} --prior "${PRIOR:-}" \
      --describe "${DESCRIBE:-}" --prior-samples "${PRIOR_SAMPLES:-}" --out-dir "$OUT_DIR" --tag "job$SLURM_JOB_ID" ;;
  *) echo "unknown STEP=$STEP" >&2; exit 2 ;;
esac
cp -- "$OUT_DIR"/*"job$SLURM_JOB_ID"* "$OUT/" 2>/dev/null || true
echo "fin=$(date -Is)"
