#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fragpair
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Pairwise cluster bootstrap (scripts/c3_pairwise.py) between configs of an eval rows parquet.
# ROWS=reports/frag_v31_<tag>_rows.parquet, PAIRS="A:B C:D", OUT=reports/<name>.json
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${ROWS:?set ROWS}" "${PAIRS:?set PAIRS}" "${OUT:?set OUT}"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/c3_pairwise.py "$ROWS" --pairs $PAIRS --out "$OUT"
echo "fin=$(date -Is)"
