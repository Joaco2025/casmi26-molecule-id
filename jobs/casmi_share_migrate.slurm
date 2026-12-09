#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-share-migrate
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Migrate jcastro's tree to the shared copy (user decision, 2026-11-25): data/, bundle/, pydeps/ and external_code/
# in $SRC become symlinks to $DST (made by jobs/casmi_share_p082.slurm), so both users read one copy and the
# duplicate stops counting twice against the user quota. $SRC/code stays where it is (each user keeps their own
# code tree and ROOT). Nothing is deleted: the old dirs are MOVED to $SRC/_to_delete/migrated_<stamp>/ for the
# user to remove by hand.
# Safety: (1) new files are added to $DST with --ignore-existing (never overwrites); (2) aborts before moving
# anything if another job of $USER is running or if any file differs between $SRC and $DST (size/mtime);
# Links are not compared (DST re-points the absolute ones). (3) after the swap, the code suite and the pydeps check run through the new links.
set -euo pipefail
umask 002
SRC=${SRC_ROOT:-$HOME/casmi26}
DST=${SHARED_ROOT:-/lustre/proyectos/p082/casmi26}
DIRS="data bundle pydeps external_code"
TD="$SRC/_to_delete/migrated_$(date +%Y%m%d_%H%M%S)"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) src=$SRC dst=$DST"
busy() { squeue -u "$USER" -h -t RUNNING,CONFIGURING,COMPLETING -o %i | grep -vx "$SLURM_JOB_ID" || true; }
for d in $DIRS; do
  [ -L "$SRC/$d" ] && { echo "ERROR: $SRC/$d is already a link; already migrated?" >&2; exit 1; }
  [ -d "$SRC/$d" ] && [ -d "$DST/$d" ] || { echo "ERROR: missing $SRC/$d or $DST/$d" >&2; exit 1; }
done
sync_new() { for d in $DIRS; do rsync -rlt --ignore-existing --chmod=Dug+rwx,Dg+s,Fug+rw "$SRC/$d/" "$DST/$d/"; done; }

echo "--- pass 1 (new files only) $(date -Is)"; sync_new
b=$(busy); [ -n "$b" ] && { echo "ABORT: other jobs running ($b); nothing moved" >&2; exit 3; }
echo "--- pass 2 $(date -Is)"; sync_new

echo "--- files that differ between SRC and DST (size/mtime); must be empty"
diffs=$(for d in $DIRS; do rsync -rlt --dry-run --itemize-changes "$SRC/$d/" "$DST/$d/" | grep -v '^\.d' | grep -v '^[c.]L' | sed "s#^#$d: #"; done || true)
if [ -n "$diffs" ]; then echo "$diffs" | head -50; echo "ABORT: differences found; nothing moved" >&2; exit 4; fi

echo "--- re-point absolute links into SRC"
find "$DST" -type l -lname "$SRC/*" -print0 | while IFS= read -r -d '' l; do
  t=$(readlink "$l"); n="$DST/${t#"$SRC"/}"; ln -sfn "$n" "$l"; echo "$l -> $n"
done

b=$(busy); [ -n "$b" ] && { echo "ABORT: other jobs running ($b); nothing moved" >&2; exit 3; }
echo "--- swap $(date -Is)"
mkdir -p "$TD"
for d in $DIRS; do mv "$SRC/$d" "$TD/$d"; ln -s "$DST/$d" "$SRC/$d"; ls -ld "$SRC/$d"; done

echo "--- verify through the links"
cd "$SRC/code"
.venv/bin/python scripts/check_pydeps.py
.venv/bin/pytest -q 2>&1 | tail -n 3
du -sh "$TD"
lfs quota -h -u "$USER" /lustre | tail -n 1
echo "moved to: $TD (delete by hand once happy)"
echo "fin=$(date -Is)"
