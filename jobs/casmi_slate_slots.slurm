#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-slate
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Slate policies for ranks 2..25 with rank 1 locked (scripts/slate_slots.py): round-robin by family, MMR on Morgan
# Tanimoto, reserved slots, a reversed control and oracle bounds, on the production ranker out of fold.
# Reads runs/2250563, runs/2248346/topn, runs/2248731/topn. Writes only reports/lessons/slate_slots_<job>.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_slate_slots.py
# shellcheck disable=SC2086
.venv/bin/python scripts/slate_slots.py --scores "$ROOT/runs/2250563/oof.parquet" \
  --topn "v31=$ROOT/runs/2248346/topn" "v2h=$ROOT/runs/2248731/topn" \
  --procs "${SLURM_CPUS_PER_TASK:-8}" --out "reports/lessons/slate_slots_$ID.json" ${EXTRA_ARGS:-}
echo "fin=$(date -Is)"
