#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-net
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3: transductive test-test network features (casmi.netfeat) for the LTR dataset, one query set per holdout
# seed. Output runs/$ID/net with net_<variant>.parquet (row-aligned with DATA rows) + net_stats.json (records the
# label-only count of neighbour pairs sharing the truth identity; ltr_sweep_net.py --drop-same-ident removes them).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:-data/artifacts/ltr_data_enc_2247113}
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA"
.venv/bin/python scripts/ltr_sweep_net.py --data "$DATA" --out "$ROOT/runs/$ID/net"
du -sh "$ROOT/runs/$ID"/net*
echo "fin=$(date -Is)"
