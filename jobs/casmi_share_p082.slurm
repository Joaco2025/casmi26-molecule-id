#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-share-p082
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Shared copy of the project for the p082 group (teammate gcons), decided by the user on 2026-11-25.
# Copies data/, bundle/, pydeps/ and external_code/ from $SRC into a FRESH dir $DST (group p082, setgid,
# group-writable), clones the repo with --no-local (no hardlinks into the private home), rebuilds code/.venv
# against $DST/bundle, registers $DST/pydeps and runs the test suite. Absolute symlinks into $SRC are re-pointed
# to $DST. Never overwrites: aborts if $DST already exists. $SRC is only read.
set -euo pipefail
umask 002
SRC=${SRC_ROOT:-$HOME/casmi26}
DST=${SHARED_ROOT:-/lustre/proyectos/p082/casmi26}
BRANCH=${BRANCH:-fase2}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) src=$SRC dst=$DST branch=$BRANCH"
[ -e "$DST" ] && { echo "ERROR: $DST already exists; not overwriting" >&2; exit 1; }
lfs quota -h -g p082 /lustre | tail -n 1
lfs quota -h -u "$USER" /lustre | tail -n 1

mkdir "$DST"
chgrp p082 "$DST"
chmod 2770 "$DST"
for d in data bundle pydeps external_code; do
  echo "--- copy $d $(date -Is)"
  rsync -rlt --chmod=Dug+rwx,Dg+s,Fug+rw "$SRC/$d/" "$DST/$d/"
done
mkdir "$DST/runs"

echo "--- re-point absolute symlinks"
find "$DST" -type l -lname "$SRC/*" -print0 | while IFS= read -r -d '' l; do
  t=$(readlink "$l"); n="$DST/${t#"$SRC"/}"
  ln -sfn "$n" "$l"; echo "$l -> $n"
done

echo "--- clone repo $(date -Is)"
git clone --no-local --branch "$BRANCH" "$SRC/code" "$DST/code"
git -C "$DST/code" config core.sharedRepository group
git -C "$DST/code" remote set-url origin https://github.com/Joaco2025/casmi26-molecule-id.git
mkdir -p "$DST/code/logs"
# The repo tracks data/external/SOURCES.md, so the clone gets a real code/data dir; replace it with the ../data link
# used everywhere (same layout as $SRC/code). The tracked copy is kept aside, never deleted.
if [ -d "$DST/code/data" ] && [ ! -L "$DST/code/data" ]; then
  mv "$DST/code/data" "$DST/code/.data_from_clone"
  ln -s ../data "$DST/code/data"
fi
git -C "$DST/code" status --short | head

echo "--- venv + tests $(date -Is)"
CASMI_ROOT="$DST" bash "$DST/code/jobs/casmi_setup.slurm"
echo "$DST/pydeps" > "$DST/code/.venv/lib/python3.12/site-packages/casmi_pydeps.pth"
(cd "$DST/code" && .venv/bin/python scripts/check_pydeps.py)

echo "--- summary"
du -sh "$DST"/*
find "$DST" ! -group p082 | head -5
lfs quota -h -g p082 /lustre | tail -n 1
lfs quota -h -u "$USER" /lustre | tail -n 1
echo "fin=$(date -Is)"
