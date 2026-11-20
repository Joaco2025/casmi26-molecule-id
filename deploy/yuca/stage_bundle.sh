#!/usr/bin/env bash
# LAPTOP: build deploy/yuca/bundle/, a self-contained offline environment for yuca (whose HTTPS goes through an
# inspecting proxy, so pip/uv/curl downloads there are unreliable):
#   bundle/python/      portable CPython 3.12 (python-build-standalone, glibc >= 2.17)
#   bundle/bin/uv       uv binary
#   bundle/wheelhouse/  every wheel needed by deploy/yuca/requirements.txt (linux x86_64, cp312)
set -euo pipefail
cd "$(dirname "$0")/../.."
B=deploy/yuca/bundle
PY_REAL=$(readlink -f .venv/bin/python3)                  # uv-managed interpreter behind the project venv
PY_HOME=$(dirname "$(dirname "$PY_REAL")")
case "$PY_HOME" in */cpython-3.12.*-linux-x86_64-gnu) ;; *) echo "unexpected interpreter: $PY_HOME" >&2; exit 1;; esac

mkdir -p "$B/bin" "$B/wheelhouse"
[ -x "$B/python/bin/python3.12" ] || cp -a "$PY_HOME" "$B/python"
cp -f "$(readlink -f "$(command -v uv)")" "$B/bin/uv"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/casmi-pipenv.XXXXXX")
trap 'rm -rf -- "${TMP:?}"' EXIT
uv venv -q "$TMP/venv" --python "$PY_REAL"
uv pip install -q --python "$TMP/venv/bin/python" pip
"$TMP/venv/bin/python" -m pip download -q -r deploy/yuca/requirements.txt -d "$B/wheelhouse" \
  --only-binary=:all: --implementation cp --python-version 3.12 \
  --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64
(cd "$B" && find . -type f -name '*.whl' | sort | xargs sha256sum > wheelhouse.sha256)
du -sh "$B"/* | sort -h
