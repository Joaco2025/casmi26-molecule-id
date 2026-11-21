#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-p15-full
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Extended weight grid on the FULL pool (PubChem + COCONUT + train) over the five v2 holdouts built by
# jobs/casmi_phase15.slurm (POOL=full). Job 2247001 showed c2b still rising at analog=10 (0.001 -> 0.002 -> 0.020),
# i.e. pop dominates: this explores larger analog and smaller pop. Honest config FIRST (paired-bootstrap baseline).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
HOLDOUTS=""
for s in 0 1 2 3 4; do
  H=data/artifacts/holdout_v2_s${s}
  [ -s "$H/exclusions.json" ] || { echo "missing $H: run jobs/casmi_phase15.slurm (POOL=full) first" >&2; exit 1; }
  HOLDOUTS="$HOLDOUTS $H"
done
.venv/bin/python scripts/run_validation.py --workers "${SLURM_CPUS_PER_TASK:-16}" \
  --candidates data/artifacts/candidates.parquet --holdouts $HOLDOUTS \
  --analogs data/artifacts/analogs_val --tag "full_grid_job${SLURM_JOB_ID}" --weights \
  pop=1,coconut=0,lib=2,analog=0 \
  pop=1,coconut=0,lib=2,analog=30 pop=1,coconut=0,lib=2,analog=100 pop=1,coconut=0,lib=2,analog=300 \
  pop=0.3,coconut=0,lib=2,analog=10 pop=0.3,coconut=0,lib=2,analog=30 \
  pop=0,coconut=0,lib=2,analog=10 \
  | tee "$OUT/validation.txt"
cp -- reports/validation_*_"full_grid_job${SLURM_JOB_ID}".json "$OUT/"
echo "fin=$(date -Is)"
