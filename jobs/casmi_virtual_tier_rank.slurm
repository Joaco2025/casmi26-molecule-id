#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-vtrank
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Virtual tier, phase 2 (ranking in the harness). STAGE=rows: scripts/virtual_tier_rows.py -> runs/$ID/tier_rows
# (LIMIT=N for a smoke test). STAGE=rank: scripts/virtual_tier_rank.py on ROWS (a tier_rows dir) ->
# reports/lessons/virtual_tier_rank_$ID.json (RETRAIN=R adds the one retraining experiment). New outputs only.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${STAGE:?set STAGE}"
W=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR="/tmp/${USER}_vtr_${ID}"
mkdir -p "$TMPDIR"
export NUMBA_CACHE_DIR="$TMPDIR/numba_cache"
PY=.venv/bin/python
V31="$ROOT/runs/2248346/topn"
V2H="$ROOT/runs/2248731/topn"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) stage=$STAGE"
case "$STAGE" in
  rows)
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
    $PY scripts/virtual_tier_rows.py --topn v31="$V31" v2h="$V2H" \
      --holdout-prefix v31=data/artifacts/holdout_v31_s v2h=data/artifacts/holdout_v2h_s \
      --enc-pred v31="$ROOT/runs/2247525/enc_pred" v2h="$ROOT/code/data/artifacts/enc_pred_2247113" \
      --seeds "${SEEDS:-0,1,2,3,4}" --limit "${LIMIT:-0}" --cap "${CAP:-2000}" --workers "$W" \
      --tier "${TIER:-data/artifacts/virtual_tier_v1}" ${PARENTS:+--parents "$PARENTS"} \
      --out "$ROOT/runs/$ID/tier_rows"
    du -sh "$ROOT/runs/$ID/tier_rows" ;;
  rank)
    : "${ROWS:?set ROWS}"
    export OMP_NUM_THREADS=$W
    $PY scripts/virtual_tier_rank.py --topn v2h="$V2H" v31="$V31" \
      --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --tier-rows "$ROWS" \
      --oof "$ROOT/runs/2250563/oof.parquet" --threads 32 --rounds "${ROUNDS:-500}" --retrain-cap "${RETRAIN:-0}" \
      --limit "${LIMIT:-0}" --runs "${RUNS:-main,kind3,children}" ${MODELS_TO:+--models-to "$MODELS_TO"} \
      ${MODELS_FROM:+--models-from "$MODELS_FROM"} \
      --out "${OUTDIR:-reports/lessons}/${OUTPREFIX:-virtual_tier_rank}_$ID.json" ;;
  *) echo "unknown STAGE $STAGE" >&2; exit 1 ;;
esac
echo "fin=$(date -Is)"
