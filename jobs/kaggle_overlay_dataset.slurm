#!/bin/bash
#SBATCH -A p082
#SBATCH -J kaggle-overlay-ds
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Private Kaggle dataset jqnx25/casmi26-multiplex-overlay for the overlay stage of the GPU kernel (casmi.overlay_stage):
#   library/          SpectralLibrary of GNPS MULTIPLEX-SYNTHESIS (ingest job 2250765; SOURCES.md E4b, CC0)
#   overlay.json      stage config (tau, band_lo, min_matched, own_max)
#   overlay_stage.py  standalone copy of casmi/overlay_stage.py (the 0.353 code assets do not carry it)
#   PROVENANCE.txt, SHA256SUMS
# Built in runs/$SLURM_JOB_ID/overlay_ds (new dir), with a smoke run over the 0.353 kernel output (job 2250670).
# UPLOAD=create (first time) | version | none.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
EXT=${EXT:-$ROOT/runs/2250765/extlib/multiplex.parquet}
D="$ROOT/runs/${SLURM_JOB_ID:?}/overlay_ds"
DS=${DS_ID:-casmi26-multiplex-overlay}
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) ext=$EXT upload=${UPLOAD:-none} from=${FROM_DIR:-}"
if [ -n "${FROM_DIR:-}" ]; then   # upload an already built and checked dir (no rebuild)
  D="$FROM_DIR"
  (cd "$D" && sha256sum -c --quiet SHA256SUMS) && echo "SHA256SUMS ok: $D"
else
.venv/bin/python scripts/build_overlay_dataset.py --ext "$EXT" --out "$D" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  --smoke-sub "$ROOT/runs/2250670/kernel_output/submission.csv" --test data/test.parquet --library data/artifacts/library
printf 'ext\t%s\ncommit\t%s\njob\t%s\nsource\tGNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL partitions 1-6 (CC0), SOURCES.md E4b\n' \
  "$EXT" "$(git rev-parse --short HEAD)" "$SLURM_JOB_ID" > "$D/PROVENANCE.txt"
cat > "$D/dataset-metadata.json" <<EOM
{
  "title": "$DS",
  "id": "jqnx25/$DS",
  "licenses": [{"name": "CC0-1.0"}],
  "description": "Spectral library built from the public GNPS MULTIPLEX-SYNTHESIS-LIBRARY-ALL (partitions 1-6, CC0) with the code of the CASMI 2026 ruta-3 repo, plus the rank-1 overlay stage config and module. Built by jobs/kaggle_overlay_dataset.slurm."
}
EOM
(cd "$D" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
fi
du -sh "$D"
if [ "${UPLOAD:-none}" != "none" ]; then
  export REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
  K="$ROOT/kaggle-cli-venv/bin/kaggle"
  if [ "$UPLOAD" = "create" ]; then
    "$K" datasets create -p "$D" --dir-mode zip
  else
    "$K" datasets version -p "$D" --dir-mode zip -m "${MSG:-update}"
  fi
fi
echo "fin=$(date -Is)"
