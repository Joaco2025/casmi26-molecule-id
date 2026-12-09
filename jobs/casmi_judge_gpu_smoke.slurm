#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-judge-gpu-smoke
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Diagnoses the hang of casmi_train_judge (jobs 2251742, 2251745: no output after the first echo, ~0 CPU): each torch
# step under a timeout, with stage prints. Writes nothing outside logs/.
set -uo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) ROCR=${ROCR_VISIBLE_DEVICES:-unset} HIP=${HIP_VISIBLE_DEVICES:-unset} CUDA=${CUDA_VISIBLE_DEVICES:-unset} TMPDIR=${TMPDIR:-unset}"
echo "--- import torch"; timeout 120 .venv/bin/python -c "import torch; print('torch', torch.__version__, flush=True)"; echo "rc=$?"
echo "--- is_available"; timeout 120 .venv/bin/python -c "import torch; print('avail', torch.cuda.is_available(), torch.cuda.device_count(), flush=True)"; echo "rc=$?"
echo "--- device name"; timeout 180 .venv/bin/python -c "import torch; print('name', torch.cuda.get_device_name(0), flush=True)"; echo "rc=$?"
echo "--- matmul"; timeout 180 .venv/bin/python -c "import torch; x=torch.ones(256,256,device='cuda'); print('sum', float((x@x).sum()), flush=True)"; echo "rc=$?"
echo "fin=$(date -Is)"
