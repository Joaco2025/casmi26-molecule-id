#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-rr
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2, Task 10 (rr fix): M1 and M2 are deterministic, so rerun them on the encoder dataset only to export
# per-molecule rr files keyed '<seed>:<mid>' (the 2247113 rr files lost the seed), then the paired M2-vs-M1 bootstrap.
# Env: DATA (default data/artifacts/ltr_data_enc_2247113). Outputs: reports/ltr_oof_{M1,M2}rr_job$ID*.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:-data/artifacts/ltr_data_enc_2247113}
K=$(.venv/bin/python -c "import json,sys; print(json.load(open(sys.argv[1]))['K'])" "$DATA/recall.json")
THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA K=$K"
.venv/bin/python scripts/train_ltr.py --data "$DATA" --k "$K" --train-variant honest --features base \
  --tag "M1rr_job${ID}" --threads "$THREADS"
.venv/bin/python scripts/train_ltr.py --data "$DATA" --k "$K" --train-variant honest --features base,enc \
  --tag "M2rr_job${ID}" --threads "$THREADS"
.venv/bin/python scripts/compare_ltr_oof.py --data "$DATA" --a "reports/ltr_oof_M1rr_job${ID}_rr.json" \
  --b "reports/ltr_oof_M2rr_job${ID}_rr.json"
echo "fin=$(date -Is)"
