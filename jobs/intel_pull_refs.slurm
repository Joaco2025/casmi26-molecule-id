#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-pull-refs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive intel (official Kaggle CLI, public data only): pull the CODE + metadata of the public notebooks given
# as arguments into $ROOT/runs/$SLURM_JOB_ID/kernels/<owner>__<slug>/. Code only, never run; no dataset or weight is
# downloaded. Usage: sbatch jobs/intel_pull_refs.slurm owner/slug [owner/slug ...]
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
K="$ROOT/kaggle-cli-venv/bin/kaggle"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT/kernels"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
[ "$#" -gt 0 ] || { echo "usage: sbatch jobs/intel_pull_refs.slurm owner/slug ..." >&2; exit 2; }
for ref in "$@"; do
  d="$OUT/kernels/${ref/\//__}"
  mkdir -p "$d"
  echo "+ kaggle kernels pull $ref"
  "$K" kernels pull "$ref" -p "$d" -m || echo "FAILED exit $?: $ref"
done
du -sh "$OUT/kernels"
ls -la "$OUT"/kernels/*
echo "fin=$(date -Is)"
