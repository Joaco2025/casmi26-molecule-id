#!/usr/bin/env bash
# Download public candidate sources into data/external and record provenance in SOURCES.md.
# Large PubChem files (CID-InChI-Key 7.4 GB, CID-SID 2.0 GB) are reduced while streaming and never stored raw.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=data/external
PC=https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras
COCONUT_URL=https://coconut.s3.uni-jena.de/prod/downloads/2026-11/coconut_csv_lite-11-2026.zip
mkdir -p "$OUT"
SRC=$OUT/SOURCES.md
[ -f "$SRC" ] || printf '| file | url | downloaded (UTC) | bytes | sha256 |\n|---|---|---|---|---|\n' > "$SRC"

record() {  # record <local file> <source url / command>
  printf '| %s | %s | %s | %s | %s |\n' "$(basename "$1")" "$2" "$(date -u +%Y-%m-%dT%H:%MZ)" \
    "$(stat -c %s "$1")" "$(sha256sum "$1" | cut -d' ' -f1)" >> "$SRC"
}

if [ "${ONLY_COCONUT:-0}" != 1 ]; then
for f in CID-Mass.gz CID-SMILES.gz CID-PMID.gz; do
  if [ ! -s "$OUT/$f" ]; then
    curl -sSfL --retry 5 -o "$OUT/$f.part" "$PC/$f" && mv "$OUT/$f.part" "$OUT/$f"
    record "$OUT/$f" "$PC/$f"
  fi
done

if [ ! -s "$OUT/cid_ik.tsv.gz" ]; then
  curl -sSfL --retry 5 "$PC/CID-InChI-Key.gz" | zcat | cut -f1,3 | gzip -1 > "$OUT/cid_ik.tsv.gz.part"
  mv "$OUT/cid_ik.tsv.gz.part" "$OUT/cid_ik.tsv.gz"
  record "$OUT/cid_ik.tsv.gz" "$PC/CID-InChI-Key.gz | zcat | cut -f1,3"
fi

if [ ! -s "$OUT/cid_nsid.tsv.gz" ]; then
  # CID-SID is sorted by CID: one row per (CID, SID), so uniq -c gives the substance count per CID.
  curl -sSfL --retry 5 "$PC/CID-SID.gz" | zcat | cut -f1 | uniq -c | awk '{print $2"\t"$1}' | gzip -1 > "$OUT/cid_nsid.tsv.gz.part"
  mv "$OUT/cid_nsid.tsv.gz.part" "$OUT/cid_nsid.tsv.gz"
  record "$OUT/cid_nsid.tsv.gz" "$PC/CID-SID.gz | zcat | cut -f1 | uniq -c"
fi
fi  # ONLY_COCONUT

if [ ! -s "$OUT/coconut_lite.csv.gz" ]; then
  curl -sSfL --retry 5 -o "$OUT/coconut.zip" "$COCONUT_URL"
  record "$OUT/coconut.zip" "$COCONUT_URL"
  unzip -p "$OUT/coconut.zip" | gzip -1 > "$OUT/coconut_lite.csv.gz"
  rm -f "$OUT/coconut.zip"
fi
echo "external sources ready in $OUT"
