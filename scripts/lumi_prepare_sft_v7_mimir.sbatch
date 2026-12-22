#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=56G
#SBATCH --time=12:00:00
#SBATCH --job-name=sft-v7-prepare-mimir
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
: "${V7_BUILD_ROOT:?}"
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
args=(singularity exec --cleanenv --bind /scratch/project_465002751:/scratch/project_465002751 "$SIF" env
 HF_HOME=/scratch/project_465002751/.cache/huggingface UV_CACHE_DIR="$ROOT/.cache/uv"
 TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" PYTHONDONTWRITEBYTECODE=1
 PYTHONPATH="$V7_BUILD_ROOT/runtime/scripts:$ROOT/artifacts/wheels/gigatoken-native-sft-buffered-20260902/site"
 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
 "$ROOT/bin/uv" run --offline --no-project --python /opt/venv/bin/python python
 "$V7_BUILD_ROOT/runtime/scripts/prepare_sft_v7_mimir.py"
 --output "$V7_BUILD_ROOT/mimir-selection" --root "$ROOT/artifacts/datasets/candidates/dfm10-quality-v1-20260907" --prefixes "$V7_BUILD_ROOT/review-prefixes.json")
if [[ ${1:-} == --dry-run ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit; fi
"${args[@]}"
