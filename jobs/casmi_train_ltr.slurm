#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-train-ltr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 5: out-of-fold LambdaRank vs the rule ranker (cluster bootstrap), 4 configurations, final model for M1.
# DATA (env, default data/artifacts/ltr_data_2247098, the Task-3 dataset) holds rows_*/molecules_*/recall.json; K comes from its recall.json.
# Outputs: reports/ltr_oof_<tag>[_rr].json, runs/$ID/ltr_noenc (M1 trained on all groups).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:-data/artifacts/ltr_data_2247098}
[ -s "$DATA/recall.json" ] || { echo "missing $DATA/recall.json" >&2; exit 1; }
K=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['K'])" "$DATA/recall.json")
THREADS=${SLURM_CPUS_PER_TASK:-32}
mkdir -p "$ROOT/runs/$ID"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA K=$K"

run() {  # tag, train variant, features, extra args
  local tag=$1 var=$2 feats=$3; shift 3
  .venv/bin/python scripts/train_ltr.py --data "$DATA" --k "$K" --train-variant "$var" --features "$feats" \
    --tag "${tag}_job${ID}" --threads "$THREADS" "$@" | tee "$ROOT/runs/$ID/${tag}.txt"
}
run M1 honest base --final "$ROOT/runs/$ID/ltr_noenc"
run M1-coco honest base,-in_coconut
run M1-rule honest base,-rule_score,-rule_rank
run M1-std std base
echo "fin=$(date -Is)"
