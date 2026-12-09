#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-mist-pairs
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# MIST 4M-aug / noaug on the cut-A truth-vs-leader pairs (scripts/mist_pairs.py; reports/lessons/mist_pairs_2026-12-02.md).
# CPU only. The MIST source (commit 48e339b) and msg_compact are extracted on the node's local disk, never on Lustre.
# h5py is not in .venv and MIST only needs it for its HDF5 reader (unused here): a one-line stub module on local disk
# lets `mist.data.featurizers` import, so the parity check runs against MIST's own merge/assign functions.
# Output: runs/$ID/mist/{pairs_mist.parquet,report.json} (2 files on Lustre).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
EXT="$ROOT/code/data/external/mist_23303289"
R="$ROOT/runs"
PAIRS=${PAIRS:-$R/judge_pairs_s02_2251664b/pairs.parquet}
LOC="${TMPDIR:-/tmp}/mist_$SLURM_JOB_ID"
mkdir -p "$LOC/stub"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) pairs=$PAIRS"
(cd "$EXT" && sha256sum -c SHA256SUMS)
tar xzf "$EXT/MIST-48e339b.tar.gz" -C "$LOC"
tar xzf "$EXT/msg_compact.tar.gz" -C "$LOC" data/compact/msg/test data/compact/msg/train/manifest.json \
  data/compact/msg/train/part_00000/structure_ids.npy data/compact/msg/val/part_00000/structure_ids.npy
SRC="$LOC/MIST-48e339be6535546c87ba4f6b81a0f787c2e4ac40"
[ -f "$SRC/src/mist/models/scaled_mist.py" ] || { echo "MIST source not found under $LOC" >&2; ls "$LOC" >&2; exit 1; }
echo "File = None  # stub; MIST's HDF5TextStore is not used here" > "$LOC/stub/h5py.py"
export PYTHONPATH="$LOC/stub" OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
.venv/bin/python scripts/mist_pairs.py run --pairs "$PAIRS" \
  --spectra "v31=$R/2251282/topn/spectra.parquet" "v2h=$R/2251286/topn/spectra.parquet" \
  --ckpt "MISTA=$EXT/mist_msg_aug.ckpt" "MISTN=$EXT/mist_msg_noaug.ckpt" --primary MISTA \
  --mist-src "$SRC" --msg-cache "$LOC/data/compact/msg" --threads "${SLURM_CPUS_PER_TASK:-16}" \
  --out "$R/$SLURM_JOB_ID/mist"
echo "fin=$(date -Is)"
