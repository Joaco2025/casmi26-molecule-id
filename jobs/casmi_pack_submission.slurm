#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-pack
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Packs everything needed for a Kaggle submission into one zip for the laptop:
#   dataset/ (staged assets dir, see scripts/stage_kaggle_assets.sh), kernel/ (infer.py + kernel-metadata.json),
#   SUBMISSION.md (steps). Usage: ASSETS=kaggle/assets/<version> [KERNEL_DIR=kaggle/inference_gpu] sbatch jobs/casmi_pack_submission.slurm
# Output: $ROOT/runs/$SLURM_JOB_ID/casmi26_submission_<version>.zip (fresh dir; nothing is deleted).
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ASSETS=${ASSETS:?set ASSETS=kaggle/assets/<version>}
[ -s "$ASSETS/dataset-metadata.json" ] || { echo "missing $ASSETS/dataset-metadata.json" >&2; exit 1; }
V=${NAME:-$(basename "$ASSETS")}   # NAME: another zip name for the same assets (e.g. a kernel-config variant)
OUT="$ROOT/runs/$SLURM_JOB_ID"
B="$OUT/casmi26_submission_$V"
echo "job=$SLURM_JOB_ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD) assets=$ASSETS"

mkdir -p "$B/kernel"
cp -rL "$ASSETS" "$B/dataset"
KDIR=${KERNEL_DIR:-kaggle/inference}   # kaggle/inference_gpu for the GPU kernel (ICEBERG stage)
cp -L "$KDIR/infer.py" "$KDIR/kernel-metadata.json" "$B/kernel/"
[ ! -s "$KDIR/README.md" ] || cp "$KDIR/README.md" "$B/"
cp kaggle/SUBMISSION.md "$B/"
grep -n "^DEFAULT_WEIGHTS" "$B/kernel/infer.py"

cd "$OUT"
zip -q -r "casmi26_submission_$V.zip" "casmi26_submission_$V"
ls -la "$OUT"
unzip -l "casmi26_submission_$V.zip" | tail -n 1
echo "zip=$OUT/casmi26_submission_$V.zip"
echo "fin=$(date -Is)"
