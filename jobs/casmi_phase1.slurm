#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-phase1
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase-1 pipeline on CPU: spectral library, full PubChem+COCONUT pool, holdout, local validation and an
# inference timing check. Shared artifacts in $ROOT/data/artifacts are built once (skipped when present, written
# under a temporary name and moved into place); per-run reports go to the new directory $ROOT/runs/$SLURM_JOB_ID.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT" data/artifacts
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
echo "commit=$(git rev-parse --short HEAD)" | tee "$OUT/commit.txt"

PY=.venv/bin/python
W=${SLURM_CPUS_PER_TASK:-8}
SCR="/scratch/$USER/${SLURM_JOB_ID:?}"      # node-local, purged after 7 days; only DuckDB spill and partial files
mkdir -p "$SCR"
step() { echo "[$(date -Is)] $*"; }

# POOL=full (default): PubChem + COCONUT + train. POOL=reduced: COCONUT + train only (no PubChem files needed;
# writes candidates_reduced.parquet so it never shadows the full pool).
POOL=${POOL:-full}
NEEDED="data/train.parquet data/test.parquet data/sample_submission.csv data/external/coconut_lite.csv.gz"
if [ "$POOL" = full ]; then
  NEEDED="$NEEDED data/external/CID-Mass.gz data/external/CID-SMILES.gz data/external/CID-PMID.gz"
  NEEDED="$NEEDED data/external/cid_ik.tsv.gz data/external/cid_nsid.tsv.gz"
  POOL_FILE=data/artifacts/candidates.parquet
  POOL_ARGS=""
else
  POOL_FILE=data/artifacts/candidates_reduced.parquet
  POOL_ARGS="--no-pubchem"
fi
for f in $NEEDED; do
  [ -s "$f" ] || { echo "missing $f: see docs/CONTEXTO_YUCA.md (PubChem) or deploy/yuca/README.md" >&2; exit 1; }
done

if [ ! -s data/artifacts/library/meta.parquet ]; then
  step library
  $PY scripts/build_library.py --workers "$W" --out "$SCR/library"
  mv -- "$SCR/library" data/artifacts/library
fi
if [ ! -s "$POOL_FILE" ]; then
  step "candidate pool ($POOL)"
  $PY scripts/build_candidates.py --memory-limit "${DUCKDB_MEM:-80GB}" --threads "$W" \
    --temp-dir "$SCR/duckdb" --out "$SCR/candidates.parquet" $POOL_ARGS
  mv -- "$SCR/candidates.parquet" "$POOL_FILE"
fi
if [ ! -s data/artifacts/holdout/exclusions.json ]; then
  step holdout
  $PY scripts/build_holdout.py --workers "$W" --candidates "$POOL_FILE" --out "$SCR/holdout"
  mv -- "$SCR/holdout" data/artifacts/holdout
fi

step validation
$PY scripts/run_validation.py --workers "$W" --candidates "$POOL_FILE" --tag "${POOL}_job${SLURM_JOB_ID}" \
  | tee "$OUT/validation.txt"
cp -- reports/validation_*_"${POOL}_job${SLURM_JOB_ID}".json "$OUT/"

step inference timing, holdout queries, 4 workers as on Kaggle
$PY kaggle/inference/infer.py --local --queries data/artifacts/holdout/queries.parquet --workers 4 \
  --candidates "$POOL_FILE" --out "$OUT/holdout_submission.csv" | tee "$OUT/timing_holdout.txt"
step inference, visible test
$PY kaggle/inference/infer.py --local --queries data/test.parquet --sample data/sample_submission.csv \
  --workers 4 --candidates "$POOL_FILE" --out "$OUT/visible_submission.csv" | tee "$OUT/timing_visible.txt"

echo "fin=$(date -Is)"
