#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --job-name=sft-v7-render-pack
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
: "${V7_BUILD_ROOT:?}"
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
publish=(singularity exec --cleanenv --bind /scratch/project_465002751:/scratch/project_465002751 "$SIF" env
 UV_CACHE_DIR="$ROOT/.cache/uv" TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" HF_HOME=/scratch/project_465002751/.cache/huggingface PYTHONDONTWRITEBYTECODE=1
 "$ROOT/bin/uv" run --offline --no-project --python /opt/venv/bin/python python
 "$V7_BUILD_ROOT/runtime/scripts/finalize_sft_v7_sources.py" --build "$V7_BUILD_ROOT" --bench "$ROOT")
if [[ ${1:-} == --dry-run ]]; then printf '%q ' "${publish[@]}"; printf '\nThen run frozen native render/pack launcher with hash-bound recipe.\n'; exit; fi
"${publish[@]}"
export SFT_BUILD_CONFIG="$V7_BUILD_ROOT/recipe.yaml"
export SFT_BUILD_RENDERED="$ROOT/artifacts/datasets/rendered/apertus-8b-2509-sft-v7-all-128k"
export SFT_BUILD_PACKED="$ROOT/artifacts/datasets/tokenized/apertus-8b-2509-sft-v7-all-128k"
export SFT_BUILD_SCRIPTS="$V7_BUILD_ROOT/runtime/scripts" SFT_BUILD_RECORD="$V7_BUILD_ROOT"
export SFT_BUILD_RECIPE_SHA256 EUROEVAL_DECONTAMINATION_SHA256
SFT_BUILD_RECIPE_SHA256=$(sha256sum "$SFT_BUILD_CONFIG" | cut -d ' ' -f1)
EUROEVAL_DECONTAMINATION_SHA256=$(sha256sum "$ROOT/artifacts/decontamination/euroeval-da-frozen-v1.json" | cut -d ' ' -f1)
bash "$V7_BUILD_ROOT/native-build.sbatch"
