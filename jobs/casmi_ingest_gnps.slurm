#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ingest-gnps
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# GNPS ALL no-propagated (E4, approved 2026-11-28) -> runs/$ID/extlib/gnps.parquet with the train library columns,
# plus a coverage report: identities not in the current library, by GNPS sub-library, and how many are COCONUT
# members / in our candidate pool (scripts/ingest_msp.py). NIST-derived sub-libraries are dropped (casmi.extlib).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}/extlib"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/ingest_msp.py --msp data/external/gnps/ALL_GNPS_NO_PROPOGATED_2026-03-29.mgf \
  --source gnps-all-2026-03-29 --out "$OUT/gnps.parquet" --library data/artifacts/library \
  --candidates data/artifacts/candidates.parquet --workers "${SLURM_CPUS_PER_TASK:-8}" ${EXTRA_ARGS:-}
du -sh "$OUT"
echo "fin=$(date -Is)"
