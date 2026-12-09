#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dfp-avg
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Ensemble of fine-tuned DreaMS fingerprint models: averages the holdout predictions listed in PREDS (space-separated
# dirs of dreams_fp_predict.py outputs; one dir = that model alone), then the same steps as casmi_dreams_fp_cv.slurm
# from the candidate features on. TAG names the report. DROPSET=enc reads DreaMS as a replacement of the own encoder
# (drops enc_cos, enc_tani, enc_cos_rel, enc_tani_rel; a name instead of a list because sbatch --export splits on
# commas). Writes runs/$ID/* and reports/lessons/dfpcv_${TAG}_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
R="$ROOT/runs/$ID"
: "${PREDS:?set PREDS}"
TAG=${TAG:-avg}
DROP=""
case "${DROPSET:-none}" in
  none) ;;
  enc) DROP="enc_cos,enc_tani,enc_cos_rel,enc_tani_rel" ;;
  *) echo "unknown DROPSET=$DROPSET"; exit 2 ;;
esac
mkdir -p "$R"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) preds=$PREDS tag=$TAG drop=${DROP:-none}"
.venv/bin/python -m pytest -q tests/test_dreams_fp.py
# shellcheck disable=SC2086
.venv/bin/python scripts/dreams_fp_avg.py --pred $PREDS --out "$R/dfp"
HV=""
for s in 0 1 2 3 4; do
  HV="$HV v31=data/artifacts/holdout_v31_s$s v2h=data/artifacts/holdout_v2h_s$s"
done
# shellcheck disable=SC2086
.venv/bin/python scripts/dreams_fp_feats.py --pred "$R/dfp" --holdouts $HV \
  --topn "v31=$ROOT/runs/2248346/topn" "v2h=$ROOT/runs/2248731/topn" --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --out "$R/dfp_side.parquet"
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
for V in v2h=2248731 v31=2248346; do
  .venv/bin/python scripts/augment_export.py --topn "$ROOT/runs/${V#*=}/topn" --side "$R/dfp_side.parquet" \
    --variant "${V%=*}" --on seed,molecule_id,smiles --out "$R/${V%=*}/topn" --features-in "$F" --features-out "$R/features.json"
done
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$R/v2h/topn" v31="$R/v31/topn" --model-features "$R/features.json" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" --rounds 500 --ref reports/lessons/prod_P1_mix_r500.json \
  ${DROP:+--drop "$DROP"} --out "reports/lessons/dfpcv_${TAG}_$ID.json" \
  --dump-scores "$R/oof.parquet" --dump-cols dfp_cos,dfp_tani,enc_cos,enc_tani
echo "fin=$(date -Is)"
