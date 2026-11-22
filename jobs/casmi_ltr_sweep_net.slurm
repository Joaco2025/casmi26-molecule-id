#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ltr-net
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3: transductive test-test network features (casmi.netfeat) for the LTR dataset, one query set per holdout
# seed. Outputs runs/$ID/net (all neighbour pairs) and runs/$ID/net_nodup (evaluation control: neighbour pairs with
# the same truth identity removed), each with net_<variant>.parquet (row-aligned with DATA's rows) + net_stats.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
DATA=${DATA:-data/artifacts/ltr_data_enc_2247113}
export NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) data=$DATA"
.venv/bin/python scripts/ltr_sweep_net.py --data "$DATA" --out "$ROOT/runs/$ID/net"
.venv/bin/python scripts/ltr_sweep_net.py --data "$DATA" --out "$ROOT/runs/$ID/net_nodup" --drop-same-ident
du -sh "$ROOT/runs/$ID"/net*
echo "fin=$(date -Is)"
