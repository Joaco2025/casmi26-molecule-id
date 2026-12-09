#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ingest-multiplex
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# GNPS MULTIPLEX-SYNTHESIS (6 partitions) -> runs/$ID/extlib/multiplex.parquet with the train library columns, plus
# the coverage report against the current library, by sub-library, COCONUT and pool (scripts/ingest_msp.py).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}/extlib"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/ingest_msp.py --msp data/external/gnps/multiplex/MULTIPLEX-SYNTHESIS-LIBRARY-ALL-PARTITION-*.mgf \
  --source gnps-multiplex-2026-11-25 --out "$OUT/multiplex.parquet" --library data/artifacts/library \
  --candidates data/artifacts/candidates.parquet --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
du -sh "$OUT"
echo "fin=$(date -Is)"
