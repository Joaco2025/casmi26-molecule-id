#!/usr/bin/env bash
# From the laptop: copy the project (code + docs, no venv, no data) to yuca.
# Usage: deploy/yuca/sync_to_yuca.sh [ssh-host] [remote-dir]
#   ssh-host   default: yuca (an alias in ~/.ssh/config)
#   remote-dir default: ~/Enveda-CASMI-Kaggle
# Add WITH_DATA=1 to also send data/train.parquet, test.parquet and sample_submission.csv (3 GB) instead of
# re-downloading them on yuca.
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST=${1:-yuca}
DEST=${2:-~/Enveda-CASMI-Kaggle}
rsync -avh --delete \
  --exclude .venv/ --exclude data/ --exclude logs/ --exclude .pytest_cache/ --exclude '__pycache__/' \
  --exclude research/notebooks/ --exclude research/github/ --exclude research/forum/ \
  --exclude kaggle/assets/code/ --exclude kaggle/assets/library/ --exclude 'kaggle/assets/*.parquet' \
  ./ "$HOST:$DEST/"
ssh "$HOST" "mkdir -p ~/.kaggle && chmod 700 ~/.kaggle"
[ -s ~/.kaggle/access_token ] && rsync -a ~/.kaggle/access_token "$HOST:.kaggle/access_token"
if [ "${WITH_DATA:-0}" = 1 ]; then
  ssh "$HOST" "mkdir -p $DEST/data/external"
  rsync -avh --progress data/train.parquet data/test.parquet data/sample_submission.csv "$HOST:$DEST/data/"
  rsync -avh data/external/SOURCES.md "$HOST:$DEST/data/external/"
fi
echo "Synced to $HOST:$DEST. Next: ssh $HOST 'cd $DEST && deploy/yuca/setup_env.sh'"
