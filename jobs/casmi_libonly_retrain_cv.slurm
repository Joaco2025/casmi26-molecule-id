#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-libonly-retrain
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Out-of-fold retraining experiment of the lib-only audit, production recipe of jobs/casmi_ceiling.slurm (v2h + v3.1
# exports, all classes, 500 rounds, same identity folds), paired against reports/lessons/ceiling_cv_2250563.json.
# VARIANT=decoys: the library-only decoy rows of v2h:c2b and v31:c2q are dropped from TRAINING only;
# VARIANT=noinpool: the in_pool feature is dropped; VARIANT=hitdecoys: every non-truth row with a library hit of
# cosine >= 0.8 (in the pool or not) of v2h:c2b and v31:c2q is dropped from TRAINING only. Writes reports/lessons/lib_only_retrain_<VARIANT>_$ID.json and
# runs/$ID/oof.parquet (new).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${VARIANT:?set VARIANT=decoys|noinpool}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) variant=$VARIANT"
case "$VARIANT" in
  decoys) EXTRA=(--train-drop-libonly-decoys v2h:c2b,v31:c2q) ;;
  noinpool) EXTRA=(--drop in_pool) ;;
  hitdecoys) EXTRA=(--train-drop-libhit-decoys v2h:c2b,v31:c2q --decoy-min-cos 0.8) ;;
  *) echo "unknown VARIANT $VARIANT" >&2; exit 1 ;;
esac
COLS=lib_cos,lib_matched,in_pool,is_generated
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$ROOT/runs/2248731/topn" v31="$ROOT/runs/2248346/topn" \
  --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --threads 32 --rounds 500 \
  --ref reports/lessons/ceiling_cv_2250563.json --out "reports/lessons/lib_only_retrain_${VARIANT}_$ID.json" \
  --dump-scores "$ROOT/runs/$ID/oof.parquet" --dump-cols "$COLS" "${EXTRA[@]}"
echo "fin=$(date -Is)"
