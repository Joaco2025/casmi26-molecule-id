#!/bin/bash
#SBATCH -A p082
#SBATCH -J casmi-gen-smoke
#SBATCH -p cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err

# Phase 3, de novo generator: end-to-end smoke on CPU (one pool row group -> 40 training steps -> generation for a few
# class-3 molecules with the truth formula). Catches pipeline bugs before the long GPU runs. Output: runs/$ID/.
set -euo pipefail
ROOT=${CASMI_ROOT:-$HOME/casmi26}
cd "$ROOT/code"
ID=${SLURM_JOB_ID:?}
OUT="$ROOT/runs/$ID"
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
echo "job=$ID nodo=$(hostname) inicio=$(date -Is) commit=$(git rev-parse --short HEAD)"
.venv/bin/python scripts/build_generator_data.py --limit-groups 1 --target 2000000 --min-count 5 --val-rate 0.01 \
  --workers 8 --out "$OUT/gendata"
.venv/bin/python scripts/train_generator.py --data "$OUT/gendata" --out "$OUT/generator" --device cpu --no-amp \
  --d-model 64 --n-layers 2 --n-heads 4 --d-ff 128 --fp-hidden 128 --batch 32 --max-steps 40 --warmup 10 \
  --eval-every 20 --n-val 128 --n-beam-mols 3
.venv/bin/python scripts/generate_candidates.py gen --model "$OUT/generator/last" --classes 3 --limit 3 \
  --holdouts data/artifacts/holdout_v2h_s0 --beam 4 --n-return 10 --workers 2 --threads 1 --out "$OUT/gen_eval"
du -sh "$OUT"/*
echo "fin=$(date -Is)"
