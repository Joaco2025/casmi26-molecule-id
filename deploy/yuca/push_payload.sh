#!/usr/bin/env bash
# LAPTOP (needs rsync): send what git does not carry (offline env bundle, competition data, external sources) to yuca.
# Code travels with `git push yuca` (see README.md). Never deletes anything on the remote.
# Usage: deploy/yuca/push_payload.sh [bundle] [data] [external]     (default: all three)
#   CASMI_ROOT  remote project root (default /lustre/home/jcastro/casmi26)
#   YUCA_HOST   ssh host alias (default yuca)
set -euo pipefail
cd "$(dirname "$0")/../.."
HOST=${YUCA_HOST:-yuca}
ROOT=${CASMI_ROOT:-/lustre/home/jcastro/casmi26}   # remote path: never expand $HOME on the laptop
case "$ROOT" in /lustre/*/casmi26|/lustre/*/casmi26/*) ;; *) echo "refusing CASMI_ROOT=$ROOT (must be a /lustre/.../casmi26 path)" >&2; exit 2;; esac
WHAT=${*:-bundle data external}

ssh "$HOST" "mkdir -p '$ROOT/data/external' '$ROOT/logs' '$ROOT/runs'"
for w in $WHAT; do
  case "$w" in
    bundle)   [ -x deploy/yuca/bundle/bin/uv ] || { echo "run deploy/yuca/stage_bundle.sh first" >&2; exit 1; }
              rsync -ah --info=progress2 deploy/yuca/bundle/ "$HOST:$ROOT/bundle/" ;;
    data)     rsync -ah --info=progress2 data/train.parquet data/test.parquet data/sample_submission.csv "$HOST:$ROOT/data/" ;;
    external) rsync -ah --info=progress2 data/external/ "$HOST:$ROOT/data/external/" ;;
    *) echo "unknown payload: $w" >&2; exit 2 ;;
  esac
done
ssh "$HOST" "du -sh '$ROOT'/bundle '$ROOT'/data 2>/dev/null; lfs quota -h -g p082 /lustre 2>/dev/null | tail -2"
