#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-val-v3
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Harness v3 evaluation on data/artifacts/holdout_v3_s{0..4} (honest form). MODE:
#   rule  rule ranker on the full pool (analog=100 = LB 0.250 config, analog=0) and on the reduced pool
#         (the phase-1 / phase-1.5 LB configs) -> does mrr_lb_est_v3 track 0.166 / 0.227 / 0.250?
#   m1    LTR without encoder (data/artifacts/ltr_noenc)
#   m2    encoder predictions for the v3 queries (CPU) + LTR with encoder (data/artifacts/ltr_enc)
# Reports: reports/validation_<date>_v3-<mode>*_job$ID[_rr].json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) mode=${MODE:?}"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-16}
HFAM=${HFAM:-v3}   # v3 or v31 (v31: reduced-pool runs hide the class-6 truths with --reduced-pool)
RED=""; [ "$HFAM" = v31 ] && RED="--reduced-pool"
H=""
for s in 0 1 2 3 4; do
  [ -s "data/artifacts/holdout_${HFAM}_s${s}/exclusions.json" ] || { echo "missing holdout_${HFAM}_s${s}" >&2; exit 1; }
  H="$H data/artifacts/holdout_${HFAM}_s${s}"
done
val() {  # tag, extra args...
  local tag=$1; shift
  # shellcheck disable=SC2086
  $PY scripts/run_validation.py --workers "$W" --holdouts $H --analogs data/artifacts/analogs_val --tau 0.8 \
    --tag "${tag}_${HFAM}_job${ID}" "$@" | tee "$OUT/${tag}.txt"
}
case "$MODE" in
  rule)
    val v3-rule-full --candidates data/artifacts/candidates.parquet \
      --weights pop=1,coconut=0,lib=2,analog=100 pop=1,coconut=0,lib=2,analog=0
    # shellcheck disable=SC2086
    val v3-rule-reduced --candidates data/artifacts/candidates_reduced.parquet $RED \
      --weights pop=1,coconut=1,lib=2,analog=0 pop=1,coconut=0,lib=2,analog=10 ;;
  rulefull)   # LB config only (parallel split of MODE=rule)
    val v3-rule-full --candidates data/artifacts/candidates.parquet --weights pop=1,coconut=0,lib=2,analog=100 ;;
  rulered)
    # shellcheck disable=SC2086
    val v3-rule-reduced --candidates data/artifacts/candidates_reduced.parquet $RED \
      --weights pop=1,coconut=1,lib=2,analog=0 pop=1,coconut=0,lib=2,analog=10 ;;
  m1)
    val v3-m1 --candidates data/artifacts/candidates.parquet --weights pop=1,coconut=0,lib=2,analog=100 \
      --ltr data/artifacts/ltr_noenc ;;
  m2)
    mkdir -p "$OUT/enc_pred"
    for s in 0 1 2 3 4; do
      OMP_NUM_THREADS=$W $PY scripts/predict_encoder.py --model data/artifacts/encoder --device cpu \
        --queries "data/artifacts/holdout_${HFAM}_s${s}/queries.parquet" --out "$OUT/enc_pred/s${s}.parquet"
    done
    val v3-m2 --candidates data/artifacts/candidates.parquet --weights pop=1,coconut=0,lib=2,analog=100 \
      --ltr data/artifacts/ltr_enc --enc-pred "$OUT"/enc_pred/s*.parquet ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
echo "fin=$(date -Is)"
