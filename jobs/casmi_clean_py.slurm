#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-clean-py
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Like casmi_py.slurm / casmi_tests.slurm, but in a CLEAN checkout of a commit (other sessions keep uncommitted,
# sometimes broken, edits in the shared working tree): git worktree add --detach $ROOT/clean_wt_<job> $REF (default
# HEAD); every entry of $ROOT/data except external/ is symlinked into its data/. Then either
#   SCRIPT=scripts/<name>.py ARGS="..."   (in ARGS, @OUT@ is replaced by $ROOT/runs/<job>, created here), or
#   TESTS="tests/test_x.py ..."           (pytest; TESTS=all for the full suite).
# The worktree stays (git worktree remove it by hand). Override resources with sbatch -c/--mem/--time.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
REF=${REF:-HEAD}
WT="$ROOT/clean_wt_$ID"
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short "$REF") worktree=$WT script=${SCRIPT:-} tests=${TESTS:-}"
git worktree add --detach "$WT" "$REF" >/dev/null 2>&1
for p in "$ROOT"/data/*; do
  n=$(basename "$p")
  [ "$n" = external ] || [ -e "$WT/data/$n" ] || ln -s "$p" "$WT/data/$n"
done
cd "$WT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} TMPDIR=/tmp/casmi_clean_$ID NUMBA_CACHE_DIR="$OUT/numba_cache"
mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR"
unset CASMI_SELECT
PY="$ROOT/code/.venv/bin/python"
if [ -n "${TESTS:-}" ]; then
  [ "$TESTS" = all ] && TESTS=tests
  # shellcheck disable=SC2086
  "$ROOT/code/.venv/bin/pytest" -q -p no:cacheprovider $TESTS
else
  : "${SCRIPT:?set SCRIPT or TESTS}"
  case "$SCRIPT" in scripts/*.py) ;; *) echo "SCRIPT must be scripts/<name>.py" >&2; exit 1 ;; esac
  A=${ARGS:-}
  A=${A//@OUT@/$OUT}
  # shellcheck disable=SC2086
  "$PY" "$SCRIPT" $A
fi
echo "fin=$(date -Is)"
