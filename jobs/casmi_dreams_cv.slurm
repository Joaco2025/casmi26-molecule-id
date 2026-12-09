#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-dreams-cv
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Do DreaMS neighbours add to the production ranker? (1) scripts/dreams_analog_feats.py: analog features from the
# DreaMS embeddings in EMB (jobs/casmi_dreams_embed.slurm) for every candidate of the v2h and v3.1 exports;
# (2) the exports augmented with them; (3) out-of-fold CV (P1 config: all classes, 500 rounds) with the production
# features + the new ones, paired against reports/lessons/prod_P1_mix_r500.json; (4) the DreaMS analog list alone
# and fused by rank with the production ranker (scripts/rrf_two_engines.py is NOT used here: this prints the
# engine-alone MRR through the CV's base columns only). Writes runs/$ID/* and reports/lessons/dreamscv_$ID.json.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
R="$ROOT/runs/$ID"
EMB=${EMB:-$ROOT/runs/dreams_emb_v1}
mkdir -p "$R"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
export NUMBA_CACHE_DIR="/tmp/$USER-$ID/numba"; mkdir -p "$NUMBA_CACHE_DIR"
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) emb=$EMB"
.venv/bin/python -m pytest -q tests/test_dreams_analog_feats.py tests/test_np_side_features.py
H=""
for s in 0 1 2 3 4; do H="$H v31=data/artifacts/holdout_v31_s$s v2h=data/artifacts/holdout_v2h_s$s"; done
# shellcheck disable=SC2086
.venv/bin/python scripts/dreams_analog_feats.py --emb "$EMB" --holdouts $H \
  --topn "v31=$ROOT/runs/2248346/topn" "v2h=$ROOT/runs/2248731/topn" --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --out "$R/dre_side.parquet"
F=data/artifacts/ltr_gen_sel_v1_pop_top100/features.json
for V in v2h=2248731 v31=2248346; do
  .venv/bin/python scripts/augment_export.py --topn "$ROOT/runs/${V#*=}/topn" --side "$R/dre_side.parquet" \
    --variant "${V%=*}" --on seed,molecule_id,smiles --out "$R/${V%=*}/topn" --features-in "$F" --features-out "$R/features.json"
done
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$R/v2h/topn" v31="$R/v31/topn" --model-features "$R/features.json" \
  --threads "${SLURM_CPUS_PER_TASK:-32}" --rounds 500 --ref reports/lessons/prod_P1_mix_r500.json \
  --out "reports/lessons/dreamscv_$ID.json" --dump-scores "$R/oof.parquet" \
  --dump-cols dre_analog,dre_sharp,dre_nb_tani_max,dre_sim_top1,analog_score,nb_tani_max
echo "fin=$(date -Is)"
