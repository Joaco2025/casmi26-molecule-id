#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-script
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Small analysis scripts of the repo off the login node: `sbatch jobs/casmi_script.slurm scripts/<name>.py <args...>`
# (arguments are passed as given; use this form instead of --export, which splits values on commas).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=${SLURM_JOB_ID:?} nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) args=$*"
case "${1:?script}" in scripts/*.py) ;; *) echo "first argument must be scripts/<name>.py" >&2; exit 2;; esac
.venv/bin/python "$@"
echo "fin=$(date -Is)"
