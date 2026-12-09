#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-iso-pairs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# In-instrument isomer test of ICEBERG: truth-vs-best-isomer pairs (scripts/make_iso_pairs.py) of the timsTOF classes
# (v2h export classes 1 and 4 = c2b; the honest np2 panel export), scored by ICEBERG with the MassSpecGym generator
# and with fine-tuned checkpoints (GEN_FT, INTEN_FT; each defaults to the MassSpecGym one), then
# scripts/iso_pairs_eval.py. Outputs runs/$ID/{pairs_*,msg_*,ft_*} and reports/lessons/iso_pairs_<fam>_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
W="$ROOT/data/external/ms-pred/ICEBERG_2.1_msg_all"
GEN_FT=${GEN_FT:-$W/gen/best.ckpt}
INTEN_FT=${INTEN_FT:-$W/inten_contr/best.ckpt}
R="$ROOT/runs/$ID"
MSPY="$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) gen_ft=$GEN_FT"
.venv/bin/python -m pytest -q tests/test_iso_pairs.py tests/test_isomer_pairs.py
.venv/bin/python scripts/make_iso_pairs.py --topn "$ROOT/runs/2248731/topn" --classes 1,4 --out "$R/pairs_v2h"
.venv/bin/python scripts/make_iso_pairs.py --topn "$ROOT/runs/2248922/topn" --out "$R/pairs_np2"
export PYTHONPATH="$ROOT/external_code/ms-pred-e2fc3a9/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DGLBACKEND=pytorch
export HOME_DGL="$R" MPLCONFIGDIR="$R/mpl"
mkdir -p "$MPLCONFIGDIR"
for FAM in v2h np2; do
  for M in msg ft; do
    G="$W/gen/best.ckpt"; I="$W/inten_contr/best.ckpt"
    [ "$M" = ft ] && G="$GEN_FT" && I="$INTEN_FT"
    mkdir -p "$R/${M}_$FAM"
    "$MSPY" scripts/iceberg_score.py --topn "$R/pairs_$FAM" --gen-ckpt "$G" --inten-ckpt "$I" \
      --out "$R/${M}_$FAM/scores.parquet" --top 2 --workers "${SLURM_CPUS_PER_TASK:-64}"
  done
  OMP_NUM_THREADS=4 .venv/bin/python scripts/iso_pairs_eval.py --pairs "$R/pairs_$FAM" \
    --scores msg="$R/msg_$FAM/scores.parquet" ft="$R/ft_$FAM/scores.parquet" --out "reports/lessons/iso_pairs_${FAM}_$ID.json"
done
echo "fin=$(date -Is)"
