#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch-e4-index
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Index pages of the external resources approved by the user on 2026-11-28 (E4: LOTUS, PubChemLite, ChEBI,
# LIPID MAPS LMSD, GNPS), to fix exact file names, sizes and checksums before the real download. TLS stays verified;
# small files only, into runs/$ID/ (nothing under data/external is written here).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
RUN="$ROOT/runs/${SLURM_JOB_ID:?}"
mkdir -p "$RUN"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
get() { curl -fsSL --retry 3 --retry-delay 10 --max-time 600 -o "$RUN/$1" "$2" && echo "ok $1 $(stat -c %s "$RUN/$1")" || echo "FAILED $2"; }
get lotus_record.json https://zenodo.org/api/records/19360665
get pubchemlite_latest.json https://zenodo.org/api/records/4183801/versions/latest
get chebi_root.html https://ftp.ebi.ac.uk/pub/databases/chebi/
get chebi_flat.html https://ftp.ebi.ac.uk/pub/databases/chebi/flat_files/
get chebi_sdf.html https://ftp.ebi.ac.uk/pub/databases/chebi/SDF/
get lmsd_download.html https://www.lipidmaps.org/databases/lmsd/download
curl -fsSI --max-time 120 https://external.gnps2.org/gnpslibrary/ALL_GNPS_NO_PROPOGATED.mgf > "$RUN/gnps_head.txt" && echo "ok gnps head" || echo "FAILED gnps head"
echo "fin=$(date -Is)"
