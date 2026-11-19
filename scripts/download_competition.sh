#!/usr/bin/env bash
# Download the competition files into data/ and record provenance in data/external/SOURCES.md.
set -euo pipefail
cd "$(dirname "$0")/.."
KAGGLE="${KAGGLE:-.venv/bin/kaggle}"
COMP=enveda-CASMI26-molecule-id-mass-spectra
mkdir -p data data/external
"$KAGGLE" competitions download "$COMP" -p data/
for z in data/*.zip; do unzip -n -q "$z" -d data/ && rm -f "$z"; done
SRC=data/external/SOURCES.md
[ -f "$SRC" ] || printf '| file | url | downloaded (UTC) | bytes | sha256 |\n|---|---|---|---|---|\n' > "$SRC"
for f in data/train.parquet data/test.parquet data/sample_submission.csv; do
  printf '| %s | kaggle competitions download %s | %s | %s | %s |\n' "$(basename "$f")" "$COMP" \
    "$(date -u +%Y-%m-%dT%H:%MZ)" "$(stat -c %s "$f")" "$(sha256sum "$f" | cut -d' ' -f1)" >> "$SRC"
done
