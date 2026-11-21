#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-pydeps-add
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2: add the runtime deps missing from $ROOT/pydeps after jobs/casmi_pydeps.slurm (job 2247036 failed on
# `import lightgbm`: lightgbm 4.7.0 requires narwhals; torch 2.8 requires setuptools). Copies read-only from the team
# venvs in p082. Only adds: aborts if any target entry already exists. Then re-runs the CPU smoke check.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
DEST="$ROOT/pydeps"
TREES=/lustre/proyectos/p082/venvs/arboles_extra
RSNA=/lustre/proyectos/p082/venvs/rsna/lib/python3.12/site-packages
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
[ -d "$DEST" ] || { echo "ERROR: $DEST missing; run jobs/casmi_pydeps.slurm" >&2; exit 1; }

FROM_TREES="narwhals narwhals-2.27.1.dist-info"
FROM_RSNA="setuptools setuptools-84.0.0.dist-info"
for n in $FROM_TREES $FROM_RSNA; do
  [ -e "$DEST/$n" ] && { echo "ERROR: $DEST/$n already exists; not overwriting" >&2; exit 1; }
done
for n in $FROM_TREES; do cp -a "$TREES/$n" "$DEST/"; done
for n in $FROM_RSNA; do cp -a "$RSNA/$n" "$DEST/"; done
echo "# added by job $SLURM_JOB_ID on $(date -Is): $TREES: $FROM_TREES; $RSNA: $FROM_RSNA" >> "$DEST/SOURCES.txt"
du -sh "$DEST"

.venv/bin/python scripts/check_pydeps.py
echo "fin=$(date -Is)"
