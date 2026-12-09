#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch-e4
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# External resources E4, approved by the user on 2026-11-28 (for the second engine and the natural-product prior;
# research/inventario_receta_publica_2026-11-28.md). Exact files fixed from the index job 2250740/2250741. TLS stays
# verified; an existing file is never overwritten (skipped); Zenodo files are checked against their md5. Each file's
# bytes and sha256 go to runs/$ID/sources_rows.md, to be appended to data/external/SOURCES.md.
#   LOTUS frozen export 2026-04-13, Zenodo 19360665 (CC BY 4.0)                 -> data/external/lotus/
#   PubChemLite exposomics 2026-09-25 (v3.3.0), Zenodo 22953038 (CC BY 4.0)     -> data/external/pubchemlite/
#   ChEBI SDF (full, 2026-11-05) + LICENSE, EBI FTP over HTTPS (CC BY 4.0)       -> data/external/chebi/
#   LIPID MAPS LMSD ids/InChIKey/SMILES TSV (CC0) and SDF (CC BY 4.0)           -> data/external/lipidmaps/
#   GNPS ALL_GNPS_NO_PROPOGATED.mgf (2026-03-29; per-library terms; NIST-derived libraries are dropped at ingestion,
#   only GNPS-NIST14-MATCHES is exempt)                                         -> data/external/gnps/
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
EXT="$ROOT/data/external"
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$RUN" "$EXT/lotus" "$EXT/pubchemlite" "$EXT/chebi" "$EXT/lipidmaps" "$EXT/gnps"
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
Z=https://zenodo.org/api/records
fetch "$EXT/lotus/260413_frozen.csv.gz" $Z/19360665/files/260413_frozen.csv.gz/content cf0cf2afa2ca4d758b68f2e39d466f5d
fetch "$EXT/lotus/260413_frozen_metadata.csv.gz" $Z/19360665/files/260413_frozen_metadata.csv.gz/content b17048b3b77daae9ab1e480b6591aabd
fetch "$EXT/lotus/lotus_exporter.py" $Z/19360665/files/lotus_exporter.py/content af9209282f5e04586f22ed308cce66d7
fetch "$EXT/pubchemlite/PubChemLite_exposomics_20260925.csv" $Z/22953038/files/PubChemLite_exposomics_20260925.csv/content 3023e89b20e5b57bd3e2c70dc1366be1
fetch "$EXT/chebi/chebi.sdf.gz" https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/chebi.sdf.gz
fetch "$EXT/chebi/LICENSE" https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/LICENSE
fetch "$EXT/lipidmaps/lipidmaps_ids_cc0.tsv" https://lipidmaps.org/download/files/lipidmaps_ids_cc0.tsv
fetch "$EXT/lipidmaps/LMSD_sdf.zip" https://lipidmaps.org/download/files/LMSD_sdf.zip
fetch "$EXT/gnps/ALL_GNPS_NO_PROPOGATED_2026-03-29.mgf" https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf
du -sh "$EXT"/lotus "$EXT"/pubchemlite "$EXT"/chebi "$EXT"/lipidmaps "$EXT"/gnps
echo "fin=$(date -Is)"
