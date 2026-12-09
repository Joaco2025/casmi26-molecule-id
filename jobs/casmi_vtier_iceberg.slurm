#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-vtice
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# ICEBERG as judge of the virtual-tier rows (scripts/vtier_iceberg.py; harness only).
# STAGE=prep: union score of the tier rows (fold models of runs/vtier_fold_models_p1) -> runs/$ID/vti (+ topn_<v>
#   dirs for jobs/casmi_iceberg_score.slurm).
# STAGE=eval: PREP (a prep dir), TIER_ICE_V31 / TIER_ICE_V2H (ICEBERG scores of the tier rows), N (tier rows judged)
#   -> reports/lessons/virtual_tier_iceberg_$ID.json and runs/$ID/rr.parquet. New outputs only.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${STAGE:?set STAGE}"
W=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR="/tmp/${USER}_vti_${ID}" OMP_NUM_THREADS=$W
mkdir -p "$TMPDIR"
export NUMBA_CACHE_DIR="$TMPDIR/numba_cache"
PY=.venv/bin/python
V31="$ROOT/runs/2248346/topn"
V2H="$ROOT/runs/2248731/topn"
R="$ROOT/runs"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) stage=$STAGE"
case "$STAGE" in
  prep)
    $PY scripts/vtier_iceberg.py prep --topn v2h="$V2H" v31="$V31" \
      --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --models-from "$R/vtier_fold_models_p1" \
      --tier-rows "$R/2251072/tier_rows" --oof "$R/2250563/oof.parquet" --keep "${KEEP:-100}" --threads "$W" \
      --out "$R/$ID/vti" ;;
  eval)
    : "${PREP:?set PREP}" "${TIER_ICE_V31:?}" "${TIER_ICE_V2H:?}"
    mkdir -p "$R/$ID"
    $PY scripts/vtier_iceberg.py eval --prep "$PREP" --head "$R/2251097/head" --scores "$R/2250563/oof.parquet" \
      --ice "v31=$R/2250580/iceberg/scores.parquet,$R/2250704/iceberg/scores.parquet,$R/2250706/iceberg/scores.parquet" \
            "v2h=$R/2250583/iceberg/scores.parquet,$R/2250705/iceberg/scores.parquet,$R/2250707/iceberg/scores.parquet" \
      --tier-ice v31="$TIER_ICE_V31" v2h="$TIER_ICE_V2H" \
      --gates reports/lessons/virtual_tier_v2rank_2251084_gates.parquet \
      --rr-ref "$R/head_stage_oof/rr_v2.parquet" --n "${N:-30}" --m-tier "${MTIER:-10}" --threads "$W" \
      --out "${OUTDIR:-reports/lessons}/virtual_tier_iceberg_$ID.json" --rr-out "$R/$ID/rr.parquet" ;;
  *) echo "unknown STAGE $STAGE" >&2; exit 1 ;;
esac
echo "fin=$(date -Is)"
