#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-head-pair
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Paired delta of two head-stage measurements on different rankers (scripts/head_rr_pair.py): B (default the ens4
# ranker + ICEBERG + head, job 2251392) minus A (the honest twin of production + ICEBERG + head; set A). Seeds 3-4
# (the confirmation half) and all seeds. Writes reports/lessons/head_pair_${TAG}_{s34,all}_$ID.json.
# Env: A (required), B, TAG, REF_VERSION, COL.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
: "${A:?set A (reference head_rr.parquet)}"
B=${B:-$ROOT/runs/2251392/head_rr.parquet}
TAG=${TAG:-ens4head_vs_head}
COL=${COL:-rr:ice_only|reorder_r0.020}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) a=$A b=$B col=$COL"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_head_rr_pair.py
.venv/bin/python scripts/head_rr_pair.py --a "$A" --b "$B" --col "$COL" --seeds 3 4 --key "$TAG" \
  --ref "${REF_VERSION:-}" --out "reports/lessons/head_pair_${TAG}_s34_$ID.json"
.venv/bin/python scripts/head_rr_pair.py --a "$A" --b "$B" --col "$COL" --key "$TAG" \
  --ref "${REF_VERSION:-}" --out "reports/lessons/head_pair_${TAG}_all_$ID.json"
echo "fin=$(date -Is)"
