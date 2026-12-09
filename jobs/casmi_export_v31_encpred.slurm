#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-exp-enc
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# The production v3.1 export (runs/2248346/topn: same model, selection, top-N and dumped columns) with other encoder
# predictions. EP (required): dir with s0..s4.parquet. runs/2248346 used runs/2247525/enc_pred, whose encoder was
# trained with the v2 exclusions only, i.e. it saw the c2'/c2''/c3 truths of v3.1 (reports/fase3_ltr_gen.md, "el
# encoder es in-sample"); data/artifacts/enc_pred_2248046/v31 is the out-of-sample ensemble s1..s4
# (reports/fase3_encoder_sweep.md). HP (optional): holdout prefix, e.g. data/artifacts/holdout_v2h_s for the v2h
# export (runs/2248731/topn used data/artifacts/enc_pred_2247113). Output: runs/$ID/topn (new dir).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${EP:?set EP}"
ID=${SLURM_JOB_ID:?}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$ROOT/runs/$ID/numba_cache"
mkdir -p "$NUMBA_CACHE_DIR"
H=""
E=""
HP=${HP:-data/artifacts/holdout_v31_s}
for s in 0 1 2 3 4; do H="$H ${HP}${s}"; E="$E $EP/s${s}.parquet"; done
COLS=lib_cos,lib_matched,in_pool,analog_score,nb_n,nb_mcos_max,nb_mcos_mean,nb_tani_max,nb_tani_top1,pop,log_nsid,log_npmid,in_coconut,mass_err_ppm,n_pool,n_same_formula,frac_same_formula,is_pos,n_spectra,adduct_code,rule_score,rule_rank,pop_rel,analog_rel,lib_cos_rel,nb_tani_max_rel,enc_cos,enc_tani,enc_cos_rel,enc_tani_rel,is_generated,gen_depth,gen_parent_tani,gen_parent_rank,gen_parent_kind,gen_score,gen_rank,fs_int,fs_sqrt,fs_peaks,fs_top5,fs_score,fs_pen,fs_decoy,fs_excess,fs_nfrag,fs_int_rel,fs_sqrt_rel,fs_top5_rel,fs_score_rel,fs_excess_rel,fs_int_rk,fs_sqrt_rk,fs_top5_rk,fs_score_rk,fs_excess_rk,formula
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) ep=$EP hp=$HP"
# shellcheck disable=SC2086
.venv/bin/python scripts/export_topn_v31.py --holdouts $H --enc-pred $E \
  --model "selG=$ROOT/data/artifacts/ltr_gen_sel_v1_pop_top100" --n 1200 --select 500,800,1 --top-n 200 \
  --dump-cols "$COLS" --workers "${SLURM_CPUS_PER_TASK:-64}" --out "$ROOT/runs/$ID/topn"
echo "fin=$(date -Is)"
