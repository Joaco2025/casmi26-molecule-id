#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-verify
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:20:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Checklist of the Kaggle submission rule (CLAUDE.md) for one candidate: scripts/verify_candidate.py. Reads logs and
# staged assets only; writes reports/verify/<version>[_N].md + .json (never overwrites). Never submits.
# Env (pass as environment, not inside --export, because the values have spaces):
#   VERIFY_ARGS  arguments of verify_candidate.py, e.g.
#     --assets kaggle/assets/V --model data/artifacts/M --infer-log logs/inf_J.out --tests-log logs/t-full_J.out
#     --delta reports/lessons/X.json --delta-ref V_BEST [--kernel-log ../runs/J/kernel_output/casmi26-ruta3-infer.log]
#     (or --diagnostic "<decision>" instead of --delta/--delta-ref)
# Example:  export VERIFY_ARGS="..."; sbatch jobs/casmi_verify_candidate.slurm
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${VERIFY_ARGS:?set VERIFY_ARGS}"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
# shellcheck disable=SC2086
.venv/bin/python scripts/verify_candidate.py $VERIFY_ARGS
echo "fin=$(date -Is)"
