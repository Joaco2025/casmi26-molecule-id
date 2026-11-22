#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-sweep
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3: one OOF LambdaRank config of the sweep (scripts/train_ltr.py, --fold-unit molecules so every run shares
# the same fold per molecule whatever K). Env: TAG (required), K (default 500), PARAMS (LightGBM overrides,
# 'num_leaves=63,...'), FEATURES (default base,enc = M2), NET (dir with net_<variant>.parquet), FINAL (model dir),
# DATA (default data/artifacts/ltr_data_enc_2247113, read in place). Outputs: reports/fase3_sweep/ltr_oof_<TAG>[_rr].json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
TAG=${TAG:?set TAG}
K=${K:-500}
PARAMS=${PARAMS:-}
FEATURES=${FEATURES:-base,enc}
DATA=${DATA:-data/artifacts/ltr_data_enc_2247113}
THREADS=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS="$THREADS"
mkdir -p "$ROOT/runs/$ID" reports/fase3_sweep
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) tag=$TAG K=$K params=$PARAMS features=$FEATURES net=${NET:-} data=$DATA"
EXTRA=()
if [ -n "${NET:-}" ]; then EXTRA+=(--net "$NET"); fi
if [ -n "${FINAL:-}" ]; then EXTRA+=(--final "$FINAL"); fi
.venv/bin/python scripts/train_ltr.py --data "$DATA" --k "$K" --train-variant honest --features "$FEATURES" \
  --params "$PARAMS" --fold-unit molecules --tag "${TAG}" --threads "$THREADS" --reports reports/fase3_sweep \
  "${EXTRA[@]}" | tee "$ROOT/runs/$ID/${TAG}.txt"
echo "fin=$(date -Is)"
