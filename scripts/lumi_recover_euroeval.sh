#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
REV=ac79c9627c99fae3d380a79dc7cad4e3ed649ef3
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
exec singularity exec --cleanenv \
  --bind /scratch/project_465002751:/scratch/project_465002751 \
  --pwd "$ROOT/post" "$SIF" env \
  HF_HOME=/scratch/project_465002751/.cache/huggingface \
  TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" UV_CACHE_DIR="$ROOT/.cache/uv" PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH="$ROOT/.cache/source-reconstruction/EuroEval-$REV/src:$ROOT/.cache/euroeval-export-site" \
  "$ROOT/bin/uv" run --no-project --python /opt/venv/bin/python python scripts/recover_euroeval_snapshots.py \
  --output "$ROOT/artifacts/datasets/euroeval-published-snapshots/$REV" "$@"
