#!/bin/bash
# Harness verdict for other ICEBERG checkpoints (a timsTOF fine-tune) against the MassSpecGym ones of the 0.353
# kernel, on the very rows the MSG scores cover: per variant, the export's top 50 (jobs 2250580 / 2250583) plus the
# production OOF ranks [0, 100) and [100, 200) not in them (runs/iceberg_oof_cands_20261127, jobs 2250699-2250702;
# MSG scores of those: jobs 2250704-2250707). Submits the scoring jobs with the new checkpoints and, after them, the
# paired comparison (scripts/iceberg_fuse_oof.py --ref-ice). Runs on the login node: it only calls sbatch.
#
#   GEN_CKPT=runs/X/gen/best.ckpt INTEN_CKPT=runs/Y/inten/best.ckpt jobs/iceberg_swap_eval.sh [KMAX]
#
# DRY=1 prints the sbatch calls instead of submitting.
# KMAX 100 (default: scores ranks < 100) or 200. Either checkpoint may be left unset (= the MSG one). The report goes
# to reports/lessons/iceberg_swap_<tag>_<fuse job>.json; read its "vs ref" table. If it wins, build the Kaggle dataset
# with jobs/kaggle_iceberg_dataset.slurm (GEN_CKPT, INTEN_CKPT, DS_ID=casmi26-iceberg-tims) - kaggle/inference_gpu/README.md.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
KMAX=${1:-100}
R="$ROOT/runs"
O="$R/iceberg_oof_cands_20261127"
[ -n "${GEN_CKPT:-}${INTEN_CKPT:-}" ] || { echo "set GEN_CKPT and/or INTEN_CKPT"; exit 1; }
for f in ${GEN_CKPT:-} ${INTEN_CKPT:-}; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
case "$KMAX" in 100) RANGES="0_100" ;; 200) RANGES="0_100 100_200" ;; *) echo "KMAX is 100 or 200"; exit 1 ;; esac
declare -A EXPORT=([v31]=2248346 [v2h]=2248731) MSG_TOP50=([v31]=2250580 [v2h]=2250583)
declare -A MSG_OOF=([v31_0_100]=2250704 [v2h_0_100]=2250705 [v31_100_200]=2250706 [v2h_100_200]=2250707)
if [ -n "${DRY:-}" ]; then sbatch() { echo "DRY sbatch $* TOPN=${TOPN:-} EXTRA_ARGS=${EXTRA_ARGS:-} ARGS=${ARGS:-}" >&2; echo "dry$RANDOM"; }; fi   # DRY=1: print, submit nothing
X=(--export=ALL --exclude=amdcpu-hpc-02,amdcpu-hpc-03,amdcpu-hpc-04 --parsable)
jobs=() ice=() ref=()
for v in v31 v2h; do
  new=() old=("$R/${MSG_TOP50[$v]}/iceberg/scores.parquet")
  j=$(TOPN="$R/${EXPORT[$v]}/topn" EXTRA_ARGS="--top 50" sbatch "${X[@]}" jobs/casmi_iceberg_score.slurm)
  jobs+=("$j"); new+=("$R/$j/iceberg/scores.parquet")
  for rg in $RANGES; do
    j=$(TOPN="$O/${v}_$rg" EXTRA_ARGS="--top 200" sbatch "${X[@]}" jobs/casmi_iceberg_score.slurm)
    jobs+=("$j"); new+=("$R/$j/iceberg/scores.parquet"); old+=("$R/${MSG_OOF[${v}_$rg]}/iceberg/scores.parquet")
  done
  ice+=("$v=$(IFS=,; echo "${new[*]}")"); ref+=("$v=$(IFS=,; echo "${old[*]}")")
done
dep=$(IFS=:; echo "${jobs[*]}")
run_of() { [ -n "$1" ] && basename "$(dirname "$(dirname "$1")")" || echo msg; }   # runs/<job>/gen/best.ckpt -> <job>
tag="g$(run_of "${GEN_CKPT:-}")_i$(run_of "${INTEN_CKPT:-}")"
tops="25 50"; [ "$KMAX" -ge 100 ] && tops="$tops 100"; [ "$KMAX" -ge 200 ] && tops="$tops 200"
f=$(SCRIPT=scripts/iceberg_fuse_oof.py ARGS="--scores $R/2250563/oof.parquet --ice ${ice[*]} --ref-ice ${ref[*]} --tops $tops --lams 0.5 1 --out reports/lessons/iceberg_swap_${tag}_K${KMAX}.json" \
  sbatch "${X[@]}" --dependency=afterok:"$dep" --time=02:00:00 --mem=64G jobs/casmi_py.slurm)
echo "scoring jobs: ${jobs[*]}"
echo "comparison job: $f -> reports/lessons/iceberg_swap_${tag}_K${KMAX}.json (log logs/casmi-py_$f.out)"
