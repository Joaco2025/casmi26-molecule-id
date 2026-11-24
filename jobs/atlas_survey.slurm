#!/bin/bash
#SBATCH -A p082
#SBATCH -J atlas-survey
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Size / coverage survey of the ICEBERG PubChem atlas for the COCONUT candidates (scripts/atlas_survey.py; probe
# approved by the user on 2026-11-24). Reads ~1 GB of public formula files into the node's temporary directory, one
# at a time, keeps none of them; writes runs/$ID/atlas_survey/{sizes.tsv,coverage.tsv,summary.json}. No credentials.
# EXTRA_ARGS: e.g. "--n-size 300 --n-cover 20 --cap-mb 100".
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
T=$(mktemp -d "${TMPDIR:-/tmp}/atlas_survey_XXXXXX")
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) tmp=$T"
# shellcheck disable=SC2086
.venv/bin/python scripts/atlas_survey.py --out "$ROOT/runs/$SLURM_JOB_ID/atlas_survey" --tmp "$T" ${EXTRA_ARGS:-}
# the last formula file stays in the node temporary directory (purged by the system); nothing is deleted here
echo "fin=$(date -Is)"
