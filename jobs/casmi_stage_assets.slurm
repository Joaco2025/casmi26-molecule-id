#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-stage
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Stages kaggle/assets/$VERSION with scripts/stage_kaggle_assets.sh (fresh dir; fails if it exists; never deletes).
# Env: VERSION (required), LTR_GEN (optional ltr_gen model dir), CANDIDATES (optional). Then run
# ASSETS=kaggle/assets/$VERSION sbatch jobs/casmi_pack_submission.slurm.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
VERSION=${VERSION:?set VERSION}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) version=$VERSION ltr_gen=${LTR_GEN:-none}"
bash scripts/stage_kaggle_assets.sh "$VERSION"
ls -la "kaggle/assets/$VERSION"
echo "fin=$(date -Is)"
