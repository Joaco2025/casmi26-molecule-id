#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-torch-gpu
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2: torch (pydeps, ROCm 6.4) on one MI210 — is_available, bf16 transformer forward/backward. Run after
# jobs/casmi_pydeps.slurm. Writes nothing outside logs/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python scripts/check_pydeps.py --gpu
echo "fin=$(date -Is)"
