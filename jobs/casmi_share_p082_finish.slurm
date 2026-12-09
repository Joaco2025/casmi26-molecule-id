#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-share-finish
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Finish the shared copy made by jobs/casmi_share_p082.slurm (job 2248981): its test run failed only because
# casmi_setup runs pytest before $DST/pydeps (lightgbm, torch) is registered in .venv. Registers pydeps, mirrors the
# git setup of the original tree (/data excluded, data/external/SOURCES.md skip-worktree) and runs the suite.
# Only adds files; aborts if the .pth already exists.
set -euo pipefail
umask 002
DST=${SHARED_ROOT:-/lustre/proyectos/p082/casmi26}
SITE="$DST/code/.venv/lib/python3.12/site-packages"
cd "$DST/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
[ -e "$SITE/casmi_pydeps.pth" ] && { echo "ERROR: $SITE/casmi_pydeps.pth already exists" >&2; exit 1; }
echo "$DST/pydeps" > "$SITE/casmi_pydeps.pth"
grep -qx '/data' .git/info/exclude || echo '/data' >> .git/info/exclude
git update-index --skip-worktree data/external/SOURCES.md
git status --short | head
.venv/bin/python scripts/check_pydeps.py
.venv/bin/pytest -q
echo "fin=$(date -Is)"
