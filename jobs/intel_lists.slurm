#!/bin/bash
#SBATCH -A p082
#SBATCH -J intel-lists
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Competitive-intel step 1 (public metadata only, official Kaggle CLI): leaderboard (top-100 view + full CSV),
# public kernel lists of the competition by score, votes, creation and run date, and each top team's public
# leaderboard submission. Writes only into the new dir $ROOT/runs/$SLURM_JOB_ID/. Reads no secrets.
set -euo pipefail    # each kaggle call tolerates its own failure via run() (logged), the rest keeps going
ROOT=${CASMI_ROOT:-$HOME/casmi26}
K="$ROOT/kaggle-cli-venv/bin/kaggle"
PY="$ROOT/kaggle-cli-venv/bin/python"
SLUG=enveda-CASMI26-molecule-id-mass-spectra
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT/lb" "$OUT/lists" "$OUT/teams"
export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
run() { echo "+ kaggle $*"; "$K" "$@" || echo "FAILED exit $?: kaggle $*"; }

run competitions leaderboard "$SLUG" -s --page-size 100 -v > "$OUT/lb/top100.csv"
run competitions leaderboard "$SLUG" -d -p "$OUT/lb" -q
for z in "$OUT"/lb/*.zip; do if [ -e "$z" ]; then "$PY" -I -m zipfile -e "$z" "$OUT/lb/" || echo "unzip failed"; fi; done
ls -la "$OUT/lb"

for sort in scoreDescending voteCount dateCreated dateRun hotness; do
  for page in 1 2 3; do
    run kernels list --competition "$SLUG" --sort-by "$sort" --page-size 100 -p "$page" -v \
      > "$OUT/lists/kernels_${sort}_p${page}.csv"
  done
done
wc -l "$OUT"/lists/*.csv

# Public LB submission of the top-30 teams (description / date only; regular comps expose just that one).
{ tail -n +2 "$OUT/lb/top100.csv" | grep -E "^[0-9]+," | head -30 | cut -d, -f1 || true; } | while read -r tid; do
  run competitions team-submissions "$tid" -v > "$OUT/teams/team_${tid}.csv"
done
echo "fin=$(date -Is)"
