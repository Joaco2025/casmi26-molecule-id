#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-gpu-probe
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2 GPU probe (read-only): GPU architecture, amdgpu driver, ROCm runtimes available as modules, glibc.
# Decides which PyTorch ROCm wheel can run on the MI210 nodes. Writes nothing outside logs/.
set -euo pipefail
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
echo "--- glibc"; ldd --version | head -n 1
echo "--- amdgpu driver"; cat /sys/module/amdgpu/version 2>/dev/null || modinfo -F version amdgpu 2>/dev/null || echo "n/a"
echo "--- /opt/rocm"; ls -d /opt/rocm* 2>/dev/null || true; cat /opt/rocm/.info/version 2>/dev/null || true
echo "--- ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset} HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-unset}"
for v in 7.2.2 6.4.3; do
  echo "=== module rocm/$v"
  ( module load "rocm/$v" && which rocminfo && rocminfo | grep -E '^\s+(Name|Marketing Name|Compute Unit):' | head -n 12 \
    && rocm-smi --showproductname --showmeminfo vram --showdriverversion 2>/dev/null | head -n 30 ) || echo "module rocm/$v failed"
done
echo "fin=$(date -Is)"
