#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-analog-ctrl
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Controls for the analog gain on class 2b (see scripts/analog_controls.py): per-molecule diagnostics and the
# negative control with permuted neighbour sets. Inputs from jobs/casmi_phase15.slurm (POOL=reduced). Writes to the
# new directory $ROOT/runs/$SLURM_JOB_ID and reports/analog_controls_<date>_<tag>.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
for f in data/artifacts/holdout_v2_s0_reduced/exclusions.json data/artifacts/analogs_val/keys.parquet data/artifacts/candidates_reduced.parquet; do
  [ -s "$f" ] || { echo "missing $f: run jobs/casmi_phase15.slurm (POOL=reduced) first" >&2; exit 1; }
done
.venv/bin/python scripts/analog_controls.py --workers "${SLURM_CPUS_PER_TASK:-16}" --out "$OUT" \
  --tag "reduced_job${SLURM_JOB_ID}" | tee "$OUT/controls.txt"
echo "fin=$(date -Is)"
