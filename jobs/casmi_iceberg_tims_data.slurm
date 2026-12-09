#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ice-tims-data
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# ICEBERG in-instrument fine-tuning data (enveda-180 timsTOF, honest exclusions):
#   1. tests of scripts/build_iceberg_tims.py (repo .venv)
#   2. build the dataset (ms-pred env): data/artifacts/iceberg_tims_${TAG} (refuses to overwrite)
#   3. MAGMa fragment labels (ms-pred run_magma.py) -> <dataset>/magma_outputs
#   4. subformula assignment (ms-pred 01_assign_subformulae.py) -> <dataset>/subformulae/no_subform.hdf5
# Env: TAG (required), N_STRUCT (default 2000), PER_STRUCT (2), ADDUCTS ([M+H]+). Prints the time of each stage.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
TAG=${TAG:?set TAG}
N=${N_STRUCT:-2000}
MSP="$ROOT/external_code/ms-pred-e2fc3a9"
PY="$ROOT/${VENV_NAME:-mspred-venv-b}/bin/python"
OUT="$ROOT/code/data/artifacts/iceberg_tims_${TAG}"
W=${SLURM_CPUS_PER_TASK:-64}
export OMP_NUM_THREADS=1
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) tag=$TAG n=$N"
.venv/bin/python -m pytest -q tests/test_build_iceberg_tims.py
t0=$(date +%s)
PYTHONPATH="$ROOT/code" "$PY" scripts/build_iceberg_tims.py --out "$OUT" --max-structures "$N" \
  --per-structure "${PER_STRUCT:-2}" --adducts "${ADDUCTS:-[M+H]+}" \
  --excl data/artifacts/encoder_excl_v31.json data/artifacts/encoder_excl.json \
  --holdouts data/artifacts/holdout_v2_s data/artifacts/holdout_v2h_s data/artifacts/holdout_v3_s \
             data/artifacts/holdout_v31_s data/artifacts/holdout_v31np_s data/artifacts/holdout_v31nph_s \
             data/artifacts/holdout_v31x_s
t1=$(date +%s); echo "build: $((t1 - t0)) s"
cd "$MSP"
PYTHONPATH="$MSP/src" "$PY" src/ms_pred/magma/run_magma.py --spectra-dir "$OUT/spec_files.hdf5" \
  --output-dir "$OUT/magma_outputs" --spec-labels "$OUT/labels.tsv" --max-peaks 50 --ppm-diff 20 --workers "$W"
t2=$(date +%s); echo "magma: $((t2 - t1)) s"
mkdir -p "$OUT/subformulae"
PYTHONPATH="$MSP/src" "$PY" data_scripts/forms/01_assign_subformulae.py --data-dir "$OUT" --labels-file "$OUT/labels.tsv" \
  --use-all --output-dir-name no_subform.hdf5 --collision-source labels --num-workers "$W"
t3=$(date +%s); echo "subform: $((t3 - t2)) s"
du -sh "$OUT"; ls "$OUT" "$OUT/magma_outputs" | head -20
echo "fin=$(date -Is)"
