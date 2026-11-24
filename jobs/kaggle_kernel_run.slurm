#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-kernel-run
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=10:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Push a Kaggle kernel (new version = new run), poll its status every 2 min until it finishes, then download its
# output (submission.csv + log) into $ROOT/runs/$SLURM_JOB_ID/kernel_output. Does NOT submit to the competition.
# Usage:  sbatch jobs/kaggle_kernel_run.slurm <kernel dir with kernel-metadata.json>
# Polling a running kernel without pushing again:  KERNEL_ID=jqnx25/<kernel> sbatch jobs/kaggle_kernel_run.slurm
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
K="$ROOT/kaggle-cli-venv/bin/kaggle"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
cd "$ROOT/code"
OUT="$ROOT/runs/$SLURM_JOB_ID/kernel_output"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
if [ -z "${KERNEL_ID:-}" ]; then
  DIR=${1:?usage: sbatch jobs/kaggle_kernel_run.slurm <kernel dir>}
  KERNEL_ID=$(sed -n 's/.*"id": *"\([^"]*\)".*/\1/p' "$DIR/kernel-metadata.json" | head -n 1)
  echo "push $DIR ($KERNEL_ID)"
  "$K" kernels push -p "$DIR"
fi
sleep 30
while true; do
  # timeout: one status call hung for 4 h (job 2248219) after the kernel had completed.
  st=$(timeout 180 "$K" kernels status "$KERNEL_ID" 2>&1 || true)
  echo "$(date -Is) $st"
  case "${st,,}" in
    *complete*) break ;;
    *error*|*cancel*|*fail*) echo "kernel did not complete" >&2; break ;;
  esac
  sleep 120
done
"$K" kernels output "$KERNEL_ID" -p "$OUT" || echo "output download failed" >&2
ls -la "$OUT"
echo "--- checks in the kernel log"
grep -h -o -E 'ranker=[^ "\\]*( lightgbm=[^ "\\]*)?( encoder=[^ "\\]*)?|weights=RankWeights\([^)]*\)( analogs=[a-z]+)?|submission valid|rows=[0-9]+ seconds=[0-9]+[^"\\]{0,60}|generation: [^"\\]{0,80}|frag[a-z_]*[:=][^"\\]{0,80}|WARNING[^"\\]{0,160}|analogs DISABLED' "$OUT"/*.log 2>/dev/null | sort | uniq -c || true
[ -f "$OUT/submission.csv" ] && echo "submission.csv: $(wc -l < "$OUT/submission.csv") lines"
echo "fin=$(date -Is)"
