#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-probe
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive-intel step 0: does this compute node reach Kaggle with TLS verified, and does the official CLI
# authenticate? Reads no secrets (the CLI reads its own token). Output goes to $ROOT/runs/$SLURM_JOB_ID/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
KVENV="$ROOT/kaggle-cli-venv"
SLUG=enveda-CASMI26-molecule-id-mass-spectra
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
printf 'curl kaggle api: '
curl -sS -o /dev/null -w '%{http_code} ssl=%{ssl_verify_result}\n' --max-time 20 \
  https://www.kaggle.com/api/v1/competitions/list 2>&1 || echo "curl exit $?"
"$KVENV/bin/kaggle" --version
echo "--- auth check: leaderboard top (-s)"
"$KVENV/bin/kaggle" competitions leaderboard "$SLUG" -s > "$OUT/lb_probe.txt" 2>&1 && echo "auth OK" || echo "auth/LB FAILED exit $?"
head -8 "$OUT/lb_probe.txt"
echo "fin=$(date -Is)"
