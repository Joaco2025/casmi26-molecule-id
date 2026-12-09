#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-iceberg-ds
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Private Kaggle dataset jqnx25/casmi26-iceberg-msg for the GPU ICEBERG stage (docs/gcons_apuesta_gpu.md):
#   src/ms_pred            ms-pred code at e2fc3a9 (MIT; SOURCES.md E1)
#   ICEBERG_2.1_msg_all/   MassSpecGym checkpoints gen/ + inten_contr/ (best.ckpt, hparams.yaml; approved E1)
#   scripts/               iceberg_score.py, iceberg_subset.py of this commit
#   subset/                first N molecules of one seed of an export (timing + CPU-vs-GPU parity)
#   iceberg.json           stage config (kaggle/iceberg_gpu/iceberg.json): top K, lam, lock_first, batch, workers, deadline
#   SHA256SUMS
# Built in runs/$SLURM_JOB_ID/iceberg_ds (new dir). UPLOAD=create (first time) | version | none.
# Other checkpoints (a timsTOF fine-tune): GEN_CKPT / INTEN_CKPT (each defaults to the MassSpecGym one) and DS_ID, a NEW
# dataset id (e.g. casmi26-iceberg-tims), so the kernel of 0.353 keeps reading casmi26-iceberg-msg. They go in the same
# layout (ICEBERG_2.1_msg_all/{gen,inten_contr}/best.ckpt), which is what infer.py reads; PROVENANCE.txt says what is
# in it.
# ICEBERG_JSON: another stage config (default kaggle/iceberg_gpu/iceberg.json), e.g. kaggle/iceberg_gpu/iceberg_free.json (rank 1
# not locked, job 2250713); it also needs a new DS_ID (casmi26-iceberg-free).
# Usage: TOPN=runs/2248346/topn UPLOAD=create sbatch --export=ALL jobs/kaggle_iceberg_dataset.slurm
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
TOPN=${TOPN:-$ROOT/runs/2248346/topn}
D="$ROOT/runs/${SLURM_JOB_ID:?}/iceberg_ds"
W="$ROOT/data/external/ms-pred/ICEBERG_2.1_msg_all"
M="$ROOT/external_code/ms-pred-e2fc3a9"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) topn=$TOPN upload=${UPLOAD:-none}"
echo "gen=${GEN_CKPT:-msg} inten=${INTEN_CKPT:-msg} ds=${DS_ID:-casmi26-iceberg-msg}"
mkdir -p "$D/src" "$D/scripts" "$D/ICEBERG_2.1_msg_all/gen" "$D/ICEBERG_2.1_msg_all/inten_contr"
cp -r "$M/src/ms_pred" "$D/src/"
cp "$M/LICENSE" "$D/src/LICENSE-ms-pred"
GEN=${GEN_CKPT:-$W/gen/best.ckpt}; INTEN=${INTEN_CKPT:-$W/inten_contr/best.ckpt}; DS=${DS_ID:-casmi26-iceberg-msg}
if [ "$DS" = casmi26-iceberg-msg ] && { [ "$GEN" != "$W/gen/best.ckpt" ] || [ "$INTEN" != "$W/inten_contr/best.ckpt" ] || [ "${ICEBERG_JSON:-kaggle/iceberg_gpu/iceberg.json}" != kaggle/iceberg_gpu/iceberg.json ]; }; then
  echo "other checkpoints or config need a new DS_ID (casmi26-iceberg-msg is the dataset of the 0.353 kernel)"; exit 2
fi
cp "$GEN" "$D/ICEBERG_2.1_msg_all/gen/best.ckpt"; cp "$INTEN" "$D/ICEBERG_2.1_msg_all/inten_contr/best.ckpt"
for p in gen inten_contr; do cp "$W/$p/hparams.yaml" "$D/ICEBERG_2.1_msg_all/$p/"; done   # reference only; the ckpt carries its hparams
printf 'gen\t%s\ninten_contr\t%s\nconfig\t%s\ncommit\t%s\njob\t%s\n' "$GEN" "$INTEN" "${ICEBERG_JSON:-kaggle/iceberg_gpu/iceberg.json}" "$(git rev-parse --short HEAD)" "$SLURM_JOB_ID" > "$D/PROVENANCE.txt"
cp scripts/iceberg_score.py scripts/iceberg_subset.py "$D/scripts/"
cp "${ICEBERG_JSON:-kaggle/iceberg_gpu/iceberg.json}" "$D/iceberg.json"   # the stage config infer.py looks for (casmi.iceberg_stage.read_config)
.venv/bin/python scripts/iceberg_subset.py --topn "$TOPN" --seed "${SEED:-0}" --n "${N:-50}" --top "${TOP:-50}" --out "$D/subset"
cat > "$D/dataset-metadata.json" <<EOF
{
  "title": "$DS",
  "id": "jqnx25/$DS",
  "licenses": [{"name": "other"}],
  "description": "ICEBERG (coleygroup/ms-pred e2fc3a9, MIT) with its MassSpecGym checkpoints, plus the scoring script of the CASMI 2026 ruta-3 repo and a 50-molecule slice of a validation export, for the GPU isomer-judge stage. Built by jobs/kaggle_iceberg_dataset.slurm."
}
EOF
(cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
grep -E 'best.ckpt|iceberg_score' "$D/SHA256SUMS"
du -sh "$D"
if [ "${UPLOAD:-none}" != "none" ]; then
  export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
  K="$ROOT/kaggle-cli-venv/bin/kaggle"
  if [ "$UPLOAD" = "create" ]; then
    "$K" datasets create -p "$D" --dir-mode zip
  else
    "$K" datasets version -p "$D" --dir-mode zip -m "${MSG:-update}"
  fi
fi
echo "fin=$(date -Is)"
