#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-fetch
#SBATCH -p cpu                       # confirmar con: ssh yuca 'sinfo -s'
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Download the PubChem Extras sources (~13 GB transferred, ~7 GB kept) into $ROOT/data/external.
# NIVEL 2 (descarga > 10 GB): enviar solo con aprobación explícita del usuario en ese turno.
# UniSon's Fortinet intercepts HTTPS: if curl fails with a certificate error (curl exit 60) the job stops; never
# retry with TLS verification disabled. Fallback: download on a machine outside UniSon and copy the files over.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is)"
curl -sSfI https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-Mass.gz > /dev/null \
  || { echo "HTTPS to ftp.ncbi.nlm.nih.gov failed (certificate interception?). Stopping." >&2; exit 60; }
./scripts/download_external.sh
ls -la data/external
echo "fin=$(date -Is)"
