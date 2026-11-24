#!/bin/bash
#SBATCH -A p082
#SBATCH -J atlas-probe2
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Second read-only probe of the ICEBERG PubChem atlas (approved by the user on 2026-11-24 as "probe first"): do the
# public per-formula endpoints work WITHOUT an account, how big is a formula file, and what does the data look like?
# Saves, into runs/$ID/docs (new dir): response headers of /download_mgf for a few formulas, the first 60 kB of ONE
# formula file as a format sample, and one /api/query_smiles JSON. No credentials are used; TLS is always verified.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
DOCS="$ROOT/runs/${SLURM_JOB_ID:?}/docs"
mkdir -p "$DOCS"
B=https://iceberg-ms.mit.edu
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
for f in ${FORMULAS:-C15H10O5 C21H20O10 C30H48O3 C17H19NO3 C33H40O19 C45H74O17}; do
  for a in '%5BM%2BH%5D%2B' '%5BM-H%5D-'; do
    printf '%-12s %-16s ' "$f" "$a"
    curl -sS -o /dev/null -D "$DOCS/head_${f}_${a//%/}.txt" --max-time 60 --range 0-0 \
      -w '%{http_code} %{size_download}B %{time_total}s\n' "$B/download_mgf?formula=$f&adduct=$a" 2>&1 || echo "curl exit $?"
    grep -i "content-range\|content-length\|content-type\|www-authenticate\|location" "$DOCS/head_${f}_${a//%/}.txt" | tr -d '\r' | tr '\n' ' ' || true
    echo
    sleep 1
  done
done
echo "--- format sample: first 60 kB of ${SAMPLE:-C33H40O19} [M+H]+"
( curl -sS --max-time 60 "$B/download_mgf?formula=${SAMPLE:-C33H40O19}&adduct=%5BM%2BH%5D%2B" 2>/dev/null || true ) | head -c 60000 > "$DOCS/sample_${SAMPLE:-C33H40O19}_hplus.mgf.part"
ls -la "$DOCS/sample_${SAMPLE:-C33H40O19}_hplus.mgf.part"
echo "--- query_smiles (one structure)"
curl -sS --max-time 60 -o "$DOCS/query_smiles.json" -w '%{http_code} %{size_download}B\n' -G "$B/api/query_smiles" \
  --data-urlencode "smiles=${SMILES:-O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21}" --data-urlencode 'adduct=[M+H]+' \
  --data-urlencode 'nce=30' --data-urlencode 'instrument=' 2>&1 || echo "curl exit $?"
ls -la "$DOCS"
echo "fin=$(date -Is)"
