#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
export UV_CACHE_DIR="$ROOT/.cache/uv"
export TMPDIR="$ROOT/tmp"
mkdir -p "$TMPDIR" "$ROOT/.cache/xdg" "$UV_CACHE_DIR"
exec "$ROOT/bin/uv" run --offline --no-project --python 3.12 python \
  "$ROOT/prime-rl/tools/run_sft_reconstruction_bundle.py" "$@"
