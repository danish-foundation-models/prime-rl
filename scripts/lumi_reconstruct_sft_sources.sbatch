#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
mkdir -p "$ROOT/tmp" "$ROOT/.cache/xdg" "$ROOT/.cache/uv"
exec singularity exec --cleanenv \
  --bind /scratch/project_465002751:/scratch/project_465002751 \
  --pwd "$ROOT/post" "$SIF" env \
  HF_HOME=/scratch/project_465002751/.cache/huggingface \
  PYTHONPATH="$ROOT/artifacts/wheels/gigatoken-native-sft-buffered-20260902/site" \
  POST_ARTIFACT_ROOT="$ROOT/artifacts" \
  TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" UV_CACHE_DIR="$ROOT/.cache/uv" \
  PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-7}" \
  EUROEVAL_DECONTAMINATION_SHA256="${EUROEVAL_DECONTAMINATION_SHA256:-}" \
  "$ROOT/bin/uv" run --no-project --python /opt/venv/bin/python python scripts/reconstruct_sft_sources.py --stage "${1:?stage is required}"
