#!/usr/bin/env bash
# Stage a Kaggle dataset directory for `kaggle datasets create|version -p <dir> --dir-mode zip`.
#
# Usage: scripts/stage_kaggle_assets.sh [VERSION]
#   VERSION  name of the new directory under kaggle/assets/ (default: v<YYYYmmdd-HHMMSS>).
# Never deletes anything: it stages into a FRESH directory kaggle/assets/<VERSION> and fails if it already exists.
# Code is copied (without __pycache__/*.pyc); large artifacts are hard-linked (same filesystem) or copied.
# Staged: dataset-metadata.json, code/ (casmi, scripts), SOURCES.md, library/, analogs/ (AnalogIndex files only, phase 1.5),
# ltr/ (data/artifacts/ltr_noenc, if present), pylib/ (lightgbm + narwhals from $CASMI_ROOT/pydeps, if present),
# encoder/ (encoder.pt, encoder.json) + ltr_enc/ (data/artifacts/{encoder,ltr_enc}, only if both exist),
# ltr_gen/ (from $LTR_GEN, optional), head/ (from $HEAD_DIR, optional), candidates.parquet (from $CANDIDATES, default data/artifacts/candidates.parquet). Prints the staged path; use it as `-p` for kaggle.
set -euo pipefail
cd "$(dirname "$0")/.."
V=${1:-v$(date +%Y%m%d-%H%M%S)}
A=kaggle/assets/$V
CANDIDATES=${CANDIDATES:-data/artifacts/candidates.parquet}   # e.g. CANDIDATES=data/artifacts/candidates_reduced.parquet
[ -s "$CANDIDATES" ] || { echo "ERROR: candidate pool $CANDIDATES not found" >&2; exit 1; }
if [ -e "$A" ]; then echo "ERROR: $A already exists; pick another VERSION (this script never deletes)" >&2; exit 1; fi
mkdir -p "$A/code" "$A/library"
rsync -a --exclude '__pycache__' --exclude '*.pyc' src/casmi scripts "$A/code/"
cp data/external/SOURCES.md "$A/SOURCES.md"
cp kaggle/assets/dataset-metadata.json "$A/"
for f in data/artifacts/library/*; do ln "$f" "$A/library/" 2>/dev/null || cp "$f" "$A/library/"; done
if [ -d data/artifacts/analogs_kaggle ]; then   # AnalogIndex only; fps.npy / fps_ik.parquet are not used by inference
  mkdir -p "$A/analogs"
  for n in vec.npy keys.parquet rows.npy rows_ptr.npy n_rows.npy; do
    ln "data/artifacts/analogs_kaggle/$n" "$A/analogs/" 2>/dev/null || cp "data/artifacts/analogs_kaggle/$n" "$A/analogs/"
  done
fi
if [ -d data/artifacts/ltr_noenc ]; then   # learned reranker (model.txt + features.json)
  mkdir -p "$A/ltr"
  for f in data/artifacts/ltr_noenc/*; do ln "$f" "$A/ltr/" 2>/dev/null || cp "$f" "$A/ltr/"; done
fi
if [ -d data/artifacts/ltr_enc ] && [ -s data/artifacts/encoder/encoder.pt ] && [ -s data/artifacts/encoder/encoder.json ]; then
  mkdir -p "$A/ltr_enc" "$A/encoder"   # LTR with encoder features + the encoder (run by infer.py in a subprocess on CPU)
  for f in data/artifacts/ltr_enc/*; do ln "$f" "$A/ltr_enc/" 2>/dev/null || cp "$f" "$A/ltr_enc/"; done
  if [ -n "${ENCODER_DIRS:-}" ]; then   # ensemble: ENCODER_DIRS="dirA dirB ..." -> encoder/<basename>/ (infer.encoder_dirs)
    for d in $ENCODER_DIRS; do
      [ -s "$d/encoder.pt" ] && [ -s "$d/encoder.json" ] || { echo "ERROR: $d lacks encoder.pt/encoder.json" >&2; exit 1; }
      mkdir "$A/encoder/$(basename "$d")"
      for n in encoder.pt encoder.json; do ln "$d/$n" "$A/encoder/$(basename "$d")/" 2>/dev/null || cp "$d/$n" "$A/encoder/$(basename "$d")/"; done
    done
  else
    for n in encoder.pt encoder.json; do ln "data/artifacts/encoder/$n" "$A/encoder/" 2>/dev/null || cp "data/artifacts/encoder/$n" "$A/encoder/"; done
  fi
else
  echo "note: encoder/ or ltr_enc/ absent in data/artifacts: staging WITHOUT them (infer.py will use ltr or rule)" >&2
fi
LTR_GEN=${LTR_GEN:-}   # phase 3: LTR over pool + generated candidates, e.g. LTR_GEN=data/artifacts/ltr_gen_v1_g_nopop
if [ -n "$LTR_GEN" ]; then
  [ -s "$LTR_GEN/model.txt" ] && [ -s "$LTR_GEN/gen.json" ] || { echo "ERROR: $LTR_GEN lacks model.txt/gen.json" >&2; exit 1; }
  [ -d "$A/ltr_enc" ] || { echo "ERROR: ltr_gen needs encoder/ + ltr_enc/ (its features and per-molecule backup)" >&2; exit 1; }
  mkdir -p "$A/ltr_gen"
  cp -rl "$LTR_GEN"/. "$A/ltr_gen/" 2>/dev/null || cp -r "$LTR_GEN"/. "$A/ltr_gen/"   # includes topn_ranker/ (frag models)
  [ ! -s "$LTR_GEN/frag.json" ] || [ -s "$A/ltr_gen/topn_ranker/model.txt" ] || { echo "ERROR: frag model without topn_ranker/" >&2; exit 1; }
fi
HEAD_DIR=${HEAD_DIR:-}   # head stage (casmi.head_stage): a dir with head.json + model.txt + features.json -> head/
if [ -n "$HEAD_DIR" ]; then
  [ -s "$HEAD_DIR/head.json" ] && [ -s "$HEAD_DIR/model.txt" ] && [ -s "$HEAD_DIR/features.json" ] || { echo "ERROR: $HEAD_DIR lacks head.json/model.txt/features.json" >&2; exit 1; }
  mkdir -p "$A/head"
  cp -rl "$HEAD_DIR"/. "$A/head/" 2>/dev/null || cp -r "$HEAD_DIR"/. "$A/head/"
fi
# lightgbm 4.7.0 is py3-none (works on Kaggle's py3.13) and imports narwhals: copy both so infer.py can use pylib/
PYDEPS=${CASMI_ROOT:-$HOME/casmi26}/pydeps
for d in lightgbm lightgbm-4.7.0.dist-info narwhals narwhals-2.27.1.dist-info; do
  if [ -d "$PYDEPS/$d" ]; then
    mkdir -p "$A/pylib"
    rsync -a --exclude '__pycache__' --exclude '*.pyc' "$PYDEPS/$d" "$A/pylib/"
  fi
done
ln "$CANDIDATES" "$A/candidates.parquet" 2>/dev/null || cp "$CANDIDATES" "$A/candidates.parquet"
du -sh "$A"/*
echo "staged: $A"
