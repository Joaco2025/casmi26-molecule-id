#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-vtier
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Virtual natural-product tier (scripts/virtual_tier.py): one-step derivatives of COCONUT + LOTUS parents.
# STAGES (space-separated, in order): parents enumerate finalize recall. TIER = output dir (new, under
# data/artifacts/), SAMPLE = parent fraction for enumerate (default 1.0), CAP = products per parent (300).
# PARENTS = parents.parquet to reuse (default $TIER/parents.parquet). Every output path must be new; the script
# refuses to overwrite. DuckDB spill and multiprocessing temp files stay on node-local /tmp.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${TIER:?set TIER}" "${STAGES:?set STAGES}"
PARENTS=${PARENTS:-$TIER/parents.parquet}
SAMPLE=${SAMPLE:-1.0}
CAP=${CAP:-300}
W=${SLURM_CPUS_PER_TASK:-8}
export TMPDIR="/tmp/${USER}_vt_${SLURM_JOB_ID:?}"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1
PY=.venv/bin/python
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) tier=$TIER stages=$STAGES sample=$SAMPLE cap=$CAP"
HOLD=""
for v in v31 v2h; do for s in 0 1 2 3 4; do HOLD="$HOLD data/artifacts/holdout_${v}_s$s"; done; done
for s in 0 1 2; do HOLD="$HOLD data/artifacts/holdout_v31np_s$s"; done   # np2 panel (enveda-np-examples truths)
for st in $STAGES; do
  echo "[$(date -Is)] stage $st"
  case "$st" in
    parents) $PY scripts/virtual_tier.py parents --out "$TIER/parents.parquet" ;;
    enumerate) $PY scripts/virtual_tier.py enumerate --parents "$PARENTS" --out "$TIER" --sample-frac "$SAMPLE" \
                 --cap "$CAP" --edits "${EDITS:-v1}" --workers "$W" ;;
    finalize) $PY scripts/virtual_tier.py finalize --out "$TIER" --workers "$W" --memory-limit 150GB ;;
    routes) $PY scripts/virtual_tier.py routes --out "$TIER" --workers "$W" --memory-limit 150GB ;;
    recall) $PY scripts/virtual_tier.py recall --out "$TIER" --parents "$PARENTS" --workers "$W" \
              --memory-limit 120GB --holdouts $HOLD --oof "$ROOT/runs/2250563/oof.parquet" \
              --report "reports/lessons/virtual_tier_${SLURM_JOB_ID}.json" ;;
    *) echo "unknown stage $st" >&2; exit 1 ;;
  esac
done
du -sh "$TIER" || true
echo "fin=$(date -Is)"
