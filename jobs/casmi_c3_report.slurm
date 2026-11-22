#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-c3-report
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Aggregates c3_eval parquets: PARQUETS="runs/A/c3_s0.parquet runs/B/c3_s1.parquet ..." TAG=name.
# Output: reports/fase3_c3_${TAG}.json (summary) + markdown tables in the log. DUMP=1 also prints the raw rows.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
: "${PARQUETS:?set PARQUETS}"
# shellcheck disable=SC2086
.venv/bin/python scripts/c3_report.py $PARQUETS --out "reports/fase3_c3_${TAG:-tmp}.json"
if [ "${DUMP:-0}" = 1 ]; then
  # shellcheck disable=SC2086
  .venv/bin/python -c "import sys, pandas as pd; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80); print(pd.concat([pd.read_parquet(p) for p in sys.argv[1:]]).T.to_string())" $PARQUETS
fi
echo "fin=$(date -Is)"
