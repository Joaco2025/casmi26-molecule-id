#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-cli
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Run one kaggle CLI command from a compute node (Python is not allowed on the login node). Arguments are passed
# to `kaggle` as-is, run from the repo root. Examples:
#   sbatch jobs/kaggle_cli.slurm competitions submissions enveda-CASMI26-molecule-id-mass-spectra
#   sbatch jobs/kaggle_cli.slurm datasets version -p kaggle/assets/v2026-11-21-fase2b -m "fase2b" --dir-mode zip
#   sbatch jobs/kaggle_cli.slurm kernels push -p kaggle/inference
#   sbatch jobs/kaggle_cli.slurm kernels status jqnx25/<kernel>
# `competitions submit` spends 1 of 5 daily submissions and needs the user's explicit confirmation, so it is
# refused unless the job is sent with:  sbatch --export=ALL,KAGGLE_SUBMIT_OK=1 jobs/kaggle_cli.slurm competitions submit ...
# TLS stays verified: requests is pointed at the system CA bundle (trusts UniSon's Fortinet), never disabled.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
KVENV="$ROOT/kaggle-cli-venv"
cd "$ROOT/code"
[ "$#" -gt 0 ] || { echo "usage: sbatch jobs/kaggle_cli.slurm <kaggle args...>" >&2; exit 2; }
[ -x "$KVENV/bin/kaggle" ] || { echo "kaggle CLI missing: run jobs/kaggle_net_probe.slurm first" >&2; exit 3; }
if [ "${1:-}" = "competitions" ] && [ "${2:-}" = "submit" ] && [ "${KAGGLE_SUBMIT_OK:-0}" != "1" ]; then
  echo "refusing 'competitions submit' without KAGGLE_SUBMIT_OK=1 (needs the user's explicit confirmation)" >&2
  exit 4
fi
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
echo "kaggle $(printf '%q ' "$@")"
"$KVENV/bin/kaggle" "$@"
echo "fin=$(date -Is)"
