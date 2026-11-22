#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-enc-excl-v31
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# data/artifacts/encoder_excl_v31.json (new file, same schema as encoder_excl.json): truths of every v2, v3 and v3.1
# holdout (all classes) plus library neighbours (Morgan Tanimoto >= 0.85) of every non-c1 truth, so encoder /
# generator runs that exclude it are out of sample on v3.1. scripts/encoder_exclusions.py refuses to overwrite.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
H=""
for fam in v2 v3 v31; do
  for s in 0 1 2 3 4; do
    [ -s "data/artifacts/holdout_${fam}_s${s}/exclusions.json" ] || { echo "missing holdout_${fam}_s${s}" >&2; exit 1; }
    H="$H data/artifacts/holdout_${fam}_s${s}"
  done
done
# shellcheck disable=SC2086
.venv/bin/python scripts/encoder_exclusions.py --holdouts $H --fps data/artifacts/analogs_val --threshold 0.85 \
  --out data/artifacts/encoder_excl_v31.json
echo "fin=$(date -Is)"
