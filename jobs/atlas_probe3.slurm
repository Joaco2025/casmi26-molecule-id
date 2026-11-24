#!/bin/bash
#SBATCH -A p082
#SBATCH -J atlas-probe3
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Third read-only probe of the ICEBERG atlas (approved "probe first", 2026-11-24): latency and status of the public
# per-structure endpoint /api/query_smiles for a handful of natural products, both adducts. Bodies go to /dev/null.
set -euo pipefail
B=https://iceberg-ms.mit.edu
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
while read -r name smi; do
  for a in '[M+H]+' '[M-H]-'; do
    printf '%-14s %-7s ' "$name" "$a"
    curl -sS --max-time 60 -o /dev/null -w '%{http_code} %{size_download}B %{time_total}s\n' -G "$B/api/query_smiles" \
      --data-urlencode "smiles=$smi" --data-urlencode "adduct=$a" --data-urlencode 'nce=30' --data-urlencode 'instrument=' 2>&1 || echo "curl exit $?"
    sleep 0.5
  done
done <<'SMI'
quercetin O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12
rutin CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O
tiliroside O=C(C=Cc1ccc(O)cc1)OCC1OC(Oc2c(-c3ccc(O)cc3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O
ursolic CC1CCC2(C(=O)O)CCC3(C)C(=CCC4C5(C)CCC(O)C(C)(C)C5CCC43C)C2C1C
sample_gly CC1OC(OC2C(Oc3c(-c4ccc(O)cc4)oc4cc(O)cc(O)c4c3=O)OC(CO)C(O)C2OC2OC(C)C(O)C(O)C2O)C(O)C(O)C1O
big_drugform CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5
SMI
echo "fin=$(date -Is)"
