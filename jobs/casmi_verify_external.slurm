#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-verify-ext
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Integrity check of the PubChem files copied by hand into data/external (gzip -t), plus bytes, sha256, first row
# and modification time, for data/external/SOURCES.md. Read-only on the inputs; report in $ROOT/runs/$SLURM_JOB_ID.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
OUT="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$OUT"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
FILES="CID-Mass.gz CID-SMILES.gz CID-PMID.gz cid_ik.tsv.gz cid_nsid.tsv.gz"
for f in $FILES; do
  ( p=data/external/$f
    gzip -t "$p" && ok=ok || ok=CORRUPT
    printf '%s\t%s\t%s\t%s\n' "$f" "$(stat -c %s "$p")" "$(sha256sum "$p" | cut -d' ' -f1)" "$ok" > "$OUT/$f.tsv"
  ) &
done
wait
cat "$OUT"/*.tsv | tee "$OUT/sha256.tsv"
for f in $FILES; do echo "== $f: $(zcat "data/external/$f" | head -n 1)"; done
if grep -q CORRUPT "$OUT/sha256.tsv"; then echo "CORRUPT file(s): re-copy them" >&2; exit 1; fi
echo "fin=$(date -Is)"
