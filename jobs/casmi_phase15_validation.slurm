#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-p15-val
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Only the validation grid of jobs/casmi_phase15.slurm (artifacts already built; POOL=reduced): five v2 holdouts,
# honest config FIRST (paired-bootstrap baseline, pooled and per class), then Phase 1, then analog in {3, 10, 30}.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
HOLDOUTS=""
for s in 0 1 2 3 4; do
  H=data/artifacts/holdout_v2_s${s}_reduced
  [ -s "$H/exclusions.json" ] || { echo "missing $H: run jobs/casmi_phase15.slurm (POOL=reduced) first" >&2; exit 1; }
  HOLDOUTS="$HOLDOUTS $H"
done
.venv/bin/python scripts/run_validation.py --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --candidates data/artifacts/candidates_reduced.parquet --holdouts $HOLDOUTS \
  --analogs data/artifacts/analogs_val --tag "reduced_val_job${SLURM_JOB_ID}" --weights \
  pop=1,coconut=0,lib=2,analog=0 pop=1,coconut=1,lib=2,analog=0 \
  pop=1,coconut=0,lib=2,analog=3 pop=1,coconut=0,lib=2,analog=10 pop=1,coconut=0,lib=2,analog=30 \
  | tee "$OUT/validation.txt"
cp -- reports/validation_*_"reduced_val_job${SLURM_JOB_ID}".json "$OUT/"
echo "fin=$(date -Is)"
