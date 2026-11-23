#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fuse
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Offline fusion of new candidate signals on an exported top-N (scripts/fuse_eval.py).
# TOPN (required), SCORES="name=parquet:column ..." (required), TAG (required), EXTRA_ARGS (--lams, --combos, --top).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TOPN:?set TOPN}" "${SCORES:?set SCORES}" "${TAG:?set TAG}"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN scores=$SCORES"
# shellcheck disable=SC2086
.venv/bin/python scripts/fuse_eval.py --topn "$TOPN" --scores $SCORES --tag "$TAG" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
