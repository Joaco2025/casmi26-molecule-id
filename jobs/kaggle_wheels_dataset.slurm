#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-wheels-ds
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Private Kaggle dataset jqnx25/casmi26-py312-cu124-wheels: the offline wheels of the ICEBERG GPU stage, downloaded
# in yuca by jobs/casmi_py312_cu124_wheels.slurm (sources approved by
# the user on 2026-11-27: download.pytorch.org/whl/cu124, data.pyg.org, conda.anaconda.org/dglteam th24_cu124, PyPI).
# SRC = runs/<id>/py312_cu124 of jobs/casmi_py312_cu124_wheels.slurm (files listed in py312_cu124.txt + SHA256SUMS),
# UPLOAD=create | version | none.
# Usage: SRC=$ROOT/runs/<id>/py312_cu124 UPLOAD=create sbatch --export=ALL jobs/kaggle_wheels_dataset.slurm
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
: "${SRC:?set SRC}"
D="$ROOT/runs/${SLURM_JOB_ID:?}/wheels_ds"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) src=$SRC upload=${UPLOAD:-none}"
mkdir -p "$D"
[ -s "$SRC/py312_cu124.txt" ] || { echo "$SRC has no py312_cu124.txt (jobs/casmi_py312_cu124_wheels.slurm)" >&2; exit 1; }
for f in $(cat "$SRC/py312_cu124.txt") py312_cu124.txt SHA256SUMS; do ln "$SRC/$f" "$D/" 2>/dev/null || cp "$SRC/$f" "$D/"; done
(cd "$D" && sha256sum -c --quiet SHA256SUMS) && echo "SHA256SUMS verified"
grep -c . "$D/py312_cu124.txt"
grep -E 'torch-|dgl-|torch_scatter' "$D/SHA256SUMS"
cat > "$D/dataset-metadata.json" <<EOF
{
  "title": "casmi26-py312-cu124-wheels",
  "id": "jqnx25/casmi26-py312-cu124-wheels",
  "licenses": [{"name": "other"}],
  "description": "Offline Python 3.12 wheels for running ms-pred ICEBERG on a Kaggle GPU: torch 2.4.0+cu124 (download.pytorch.org), dgl 2.4.0 cu124 (conda package of the DGL team channel dglteam, label th24_cu124), torch-scatter 2.1.2+pt24cu124 (data.pyg.org) and their PyPI dependencies, each under its own licence. Downloaded by jobs/casmi_py312_cu124_wheels.slurm of the casmi26 repo; SHA256SUMS lists every file."
}
EOF
du -sh "$D"
if [ "${UPLOAD:-none}" != "none" ]; then
  export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
  export TMPDIR="$ROOT/runs/$SLURM_JOB_ID/tmp"; mkdir -p "$TMPDIR"   # upload resume files: node scratch gave EIO (job 2250623)
  K="$ROOT/kaggle-cli-venv/bin/kaggle"
  if [ "$UPLOAD" = "create" ]; then "$K" datasets create -p "$D" --dir-mode skip; else "$K" datasets version -p "$D" --dir-mode skip -m "${MSG:-update}"; fi
fi
echo "fin=$(date -Is)"
