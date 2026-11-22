#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-wait-sub
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Wait for a competition submission to be scored: polls `competitions submissions` every 5 min and stops when the
# row for <ref> leaves PENDING/RUNNING; prints that row (public score). Read-only.
# Usage:  sbatch jobs/kaggle_wait_submission.slurm <ref>
set -euo pipefail
REF=${1:?usage: sbatch jobs/kaggle_wait_submission.slurm <submission ref>}
COMP=${KAGGLE_COMPETITION:-enveda-CASMI26-molecule-id-mass-spectra}
ROOT=${CASMI_ROOT:-$HOME/casmi26}
K="$ROOT/kaggle-cli-venv/bin/kaggle"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) ref=$REF"
while true; do
  row=$("$K" competitions submissions "$COMP" 2>&1 | grep -E "^ *$REF " || true)
  echo "$(date -Is) ${row:-<ref not listed>}"
  case "$row" in
    ''|*PENDING*|*RUNNING*) sleep 300 ;;
    *) break ;;
  esac
done
echo "fin=$(date -Is)"
