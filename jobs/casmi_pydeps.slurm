#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-pydeps
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 2: copy lightgbm, scipy and torch (ROCm 6.4) with its runtime deps from the team's existing venvs in p082
# (read-only; owned by owen) into a FRESH project-owned dir $ROOT/pydeps, register it in .venv with a .pth file
# (appended after site-packages, so the project's numpy/pandas keep winning) and smoke-test on CPU.
# Never overwrites: aborts if $ROOT/pydeps already exists.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
DEST="$ROOT/pydeps"
TREES=/lustre/proyectos/p082/venvs/arboles_extra
RSNA=/lustre/proyectos/p082/venvs/rsna/lib/python3.12/site-packages
SITE="$ROOT/code/.venv/lib/python3.12/site-packages"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
[ -e "$DEST" ] && { echo "ERROR: $DEST already exists; not overwriting" >&2; exit 1; }
[ -d "$SITE" ] || { echo "ERROR: $SITE missing; run jobs/casmi_setup.slurm" >&2; exit 1; }

FROM_TREES="lightgbm lightgbm-4.7.0.dist-info"
FROM_RSNA="scipy scipy.libs scipy-1.18.1.dist-info torch torch-2.8.0+rocm6.4.dist-info torchgen functorch triton
 pytorch_triton_rocm-3.4.0.dist-info sympy sympy-1.14.0.dist-info mpmath mpmath-1.3.0.dist-info isympy.py
 networkx networkx-3.7.dist-info filelock filelock-4.1.1.dist-info fsspec fsspec-2026.9.0.dist-info
 jinja2 jinja2-3.1.6.dist-info markupsafe markupsafe-3.0.4.dist-info typing_extensions.py typing_extensions-4.16.0.dist-info"
echo "--- source sizes"
for n in $FROM_TREES; do du -sh "$TREES/$n"; done
for n in $FROM_RSNA; do du -sh "$RSNA/$n"; done
lfs quota -h -u "$USER" /lustre | tail -n 2

mkdir "$DEST"
for n in $FROM_TREES; do cp -a "$TREES/$n" "$DEST/"; done
for n in $FROM_RSNA; do cp -a "$RSNA/$n" "$DEST/"; done
{
  echo "# copied by job $SLURM_JOB_ID on $(date -Is) from (read-only):"
  echo "#   $TREES: $FROM_TREES"
  echo "#   $RSNA: $FROM_RSNA" | tr '\n' ' '; echo
} > "$DEST/SOURCES.txt"
du -sh "$DEST"
echo "$DEST" > "$SITE/casmi_pydeps.pth"
echo "wrote $SITE/casmi_pydeps.pth"

.venv/bin/python scripts/check_pydeps.py
echo "fin=$(date -Is)"
