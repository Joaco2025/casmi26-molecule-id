#!/bin/bash
#SBATCH -A p082
#SBATCH -J slides-text
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Text of the course slides (PDF -> txt with pdftotext), so they can be read without rendering pages.
# SRC: directory with the PDFs (read only). Output: runs/$SLURM_JOB_ID/slides_txt/<name>.txt (new directory).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
SRC=${SRC:-$HOME/curso_ml/pdfs}
OUT="$ROOT/runs/$SLURM_JOB_ID/slides_txt"
mkdir -p "$OUT"
for f in "$SRC"/*.pdf; do
  b=$(basename "$f" .pdf)
  pdftotext -layout "$f" "$OUT/$b.txt"
  echo "$b pages=$(pdfinfo "$f" | grep -i '^Pages' | tr -s ' ' | cut -d' ' -f2) bytes=$(stat -c %s "$OUT/$b.txt")"
done
echo "fin=$(date -Is)"
