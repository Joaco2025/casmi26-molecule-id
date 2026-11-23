#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ingest-msp
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# External libraries (E3) -> runs/$ID/extlib/{massbank,mona}.parquet with the train library columns, plus coverage
# reports against the current library (scripts/ingest_msp.py). EXTRA_ARGS e.g. "--limit 20000".
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}/extlib"
mkdir -p "$OUT"
EXT=data/external
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/ingest_msp.py --msp "$EXT/massbank/MassBank_NISTformat_2026.11.msp" --source massbank-2026.11 \
  --out "$OUT/massbank.parquet" --library data/artifacts/library --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
# shellcheck disable=SC2086
.venv/bin/python scripts/ingest_msp.py --msp "$EXT/mona/MoNA-export-Experimental_Spectra-msp.zip" --source mona-exp-2026.11 \
  --out "$OUT/mona.parquet" --library data/artifacts/library --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
du -sh "$OUT"
echo "fin=$(date -Is)"
