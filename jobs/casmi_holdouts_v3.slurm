#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-holdouts-v3
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3 holdouts (scripts/make_holdouts_v3.py). STAGE=bins writes data/artifacts/holdout_v3_meta/ (class 2'
# candidate bins, target bins of COCONUT-without-spectra structures, availability table); STAGE=build writes
# data/artifacts/holdout_v3_s{0..4} (honest form; never overwrites). EXTRA: extra build flags, e.g.
# --require-encoder-excluded. v2 truths are avoided by class 2'/3 so the v2-trained rankers stay out of sample.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) stage=${STAGE:?}"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-16}
case "$STAGE" in
  bins)
    $PY scripts/make_holdouts_v3.py --stage bins --workers "$W" | tee "$OUT/bins.txt" ;;
  build)
    AVOID=""
    for s in 0 1 2 3 4; do AVOID="$AVOID data/artifacts/holdout_v2_s${s}"; done
    # shellcheck disable=SC2086
    $PY scripts/make_holdouts_v3.py --stage build --workers "$W" --avoid $AVOID ${EXTRA:-} \
      --summary "reports/holdouts_v3_summary_job${SLURM_JOB_ID}.json" | tee "$OUT/build.txt" ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
echo "fin=$(date -Is)"
