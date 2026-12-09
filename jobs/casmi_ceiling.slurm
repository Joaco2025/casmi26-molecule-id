#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-ceiling
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Where are the points lost? (1) tests of scripts/ceiling.py, (2) the production ranker's out-of-fold CV (P1: v2h +
# v3.1 exports, all classes, 500 rounds, paired against reports/lessons/prod_P1_mix_r500.json) with --dump-scores,
# (3) scripts/ceiling.py on those scores. Writes runs/$ID/oof.parquet, reports/lessons/ceiling_{cv,summary}_$ID.json
# and reports/lessons/ceiling_fallos_$ID.md.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-32}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python -m pytest -q tests/test_ceiling.py
COLS=enc_cos,enc_tani,enc_cos_rel,fs_score,fs_int,fs_peaks,fs_excess,fs_decoy,pop,log_nsid,log_npmid,in_coconut,lib_cos,nb_tani_max,analog_score,is_generated,mass_err_ppm,n_same_formula,rule_rank
.venv/bin/python scripts/ltr_union_cv.py --topn v2h="$ROOT/runs/2248731/topn" v31="$ROOT/runs/2248346/topn" \
  --model-features data/artifacts/ltr_gen_sel_v1_pop_top100/features.json --threads 32 --rounds 500 \
  --ref reports/lessons/prod_P1_mix_r500.json --out "reports/lessons/ceiling_cv_$ID.json" \
  --dump-scores "$ROOT/runs/$ID/oof.parquet" --dump-cols "$COLS"
.venv/bin/python scripts/ceiling.py --scores "$ROOT/runs/$ID/oof.parquet" --workers 32 \
  --out "reports/lessons/ceiling_summary_$ID.json" --failures "reports/lessons/ceiling_fallos_$ID.md"
echo "fin=$(date -Is)"
