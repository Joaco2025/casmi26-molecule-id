#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-curated-channel
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Curated NP channel (scripts/curated_channel.py): builds the E4 membership table (LOTUS, PubChemLite, ChEBI,
# LIPID MAPS) once into CURATED (a new directory; an existing one is reused, never rewritten), then reads the
# production engine-1 OOF scores: membership of truths / rank 1 / top 25 and curated-first reorders.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
SCORES=${SCORES:-$ROOT/runs/2250563/oof.parquet}
CURATED=${CURATED:-data/artifacts/curated_e4_v1}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) scores=$SCORES curated=$CURATED"
if [ ! -d "$CURATED" ]; then
  .venv/bin/python scripts/curated_channel.py build --external data/external --out "$CURATED"
fi
.venv/bin/python scripts/curated_channel.py analyze --scores "$SCORES" --curated "$CURATED" \
  --candidates data/artifacts/candidates.parquet --out "reports/lessons/curated_channel_${SLURM_JOB_ID:?}.json"
echo "fin=$(date -Is)"
