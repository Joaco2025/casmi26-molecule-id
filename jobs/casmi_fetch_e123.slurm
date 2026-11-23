#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch-e123
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# External resources approved by the user on 2026-11-23 (E1 code, E2, E3). TLS stays verified; an existing file is
# never overwritten (skipped). Each file's bytes and sha256 go to runs/$ID/sources_rows.md, to be appended to
# data/external/SOURCES.md. Not fetched here: the MassSpecGym-trained ICEBERG/GLACIER weights (Dropbox only, and
# the Fortinet breaks Dropbox's certificate chain: they need a manual copy).
#   E1 code  ms-pred @ e2fc3a9 (MIT)                     -> data/external/ms-pred/
#   E2       DreaMS weights, Zenodo 10997887 (CC BY 4.0) -> data/external/dreams/ ; code tarball (MIT)
#   E3       MassBank-data release 2026.11 (per-record licences), MoNA experimental spectra export
#            -> data/external/massbank/, data/external/mona/ ; GNPS library index page (to choose files)
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
EXT="$ROOT/data/external"
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$RUN" "$EXT/ms-pred" "$EXT/dreams" "$EXT/massbank" "$EXT/mona" "$EXT/gnps"
ROWS="$RUN/sources_rows.md"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
fetch() {  # dest url [md5]
  local dest=$1 url=$2 md5=${3:-}
  if [ -e "$dest" ]; then echo "skip (exists) $dest"; return 0; fi
  local tmp="$dest.part.$SLURM_JOB_ID"
  if ! curl -fsSL --retry 3 --retry-delay 10 --max-time 7200 -o "$tmp" "$url"; then
    echo "FAILED $url (curl exit $?)"; return 0
  fi
  if [ -n "$md5" ] && [ "$(md5sum "$tmp" | cut -d' ' -f1)" != "$md5" ]; then
    echo "MD5 MISMATCH $url; left as $tmp"; return 0
  fi
  mv -n -- "$tmp" "$dest"
  echo "| ${dest#"$EXT"/} | $url | $(date -u +%Y-%m-%dT%H:%MZ) (job $SLURM_JOB_ID) | $(stat -c %s "$dest") | $(sha256sum "$dest" | cut -d' ' -f1) |" | tee -a "$ROWS"
}
fetch "$EXT/ms-pred/ms-pred-e2fc3a9.tar.gz" https://codeload.github.com/coleygroup/ms-pred/tar.gz/e2fc3a95022b585bc372f4e5b63ae3a2ca3b97c6
fetch "$EXT/dreams/DreaMS-main.tar.gz" https://codeload.github.com/pluskal-lab/DreaMS/tar.gz/refs/heads/main
fetch "$EXT/dreams/ssl_model.ckpt" https://zenodo.org/api/records/10997887/files/ssl_model.ckpt/content 4deee91dd4486c2b6cbcde1f200b8f50
fetch "$EXT/dreams/embedding_model.ckpt" https://zenodo.org/api/records/10997887/files/embedding_model.ckpt/content 4f6913c242b219b75e667dd1ed5add59
fetch "$EXT/massbank/MassBank_NISTformat_2026.11.msp" https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank_NISTformat.msp
fetch "$EXT/massbank/MassBank_2026.11.json" https://github.com/MassBank/MassBank-data/releases/download/2026.11/MassBank.json
fetch "$EXT/mona/MoNA-export-Experimental_Spectra-msp.zip" https://mona.fiehnlab.ucdavis.edu/rest/downloads/retrieve/ab8dc037-14e9-416f-a663-8607d16f3d39
fetch "$EXT/gnps/gnpslibrary_index.html" https://external.gnps2.org/gnpslibrary
fetch "$EXT/gnps/processed_index.html" https://external.gnps2.org/processed_gnps_data/
du -sh "$EXT"/ms-pred "$EXT"/dreams "$EXT"/massbank "$EXT"/mona "$EXT"/gnps
echo "fin=$(date -Is)"
