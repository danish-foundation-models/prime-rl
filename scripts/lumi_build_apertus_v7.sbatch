#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=24:00:00
#SBATCH --job-name=apertus-v7-data-build
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
: "${SFT_BUILD_RECORD:?}" "${SFT_BUILD_SCRIPTS:?}" "${APERTUS_FILTER_OUTPUT:?}"
: "${SFT_BUILD_CONFIG:?}" "${SFT_BUILD_RECIPE_SHA256:?}" "${EUROEVAL_DECONTAMINATION_SHA256:?}"
[[ $(sha256sum "$SFT_BUILD_CONFIG" | cut -d ' ' -f1) == "$SFT_BUILD_RECIPE_SHA256" ]]
prepare=(singularity exec --cleanenv --bind /scratch/project_465002751:/scratch/project_465002751
 --pwd "$ROOT/post" "$SIF" env HF_HOME=/scratch/project_465002751/.cache/huggingface
 UV_CACHE_DIR="$ROOT/.cache/uv" TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg"
 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
 PYTHONPATH="$SFT_BUILD_SCRIPTS:$ROOT/artifacts/wheels/gigatoken-native-sft-buffered-20260902/site"
 "$ROOT/bin/uv" run --offline --no-project --python /opt/venv/bin/python python
 "$SFT_BUILD_SCRIPTS/build_apertus_filtered_sources.py"
 --root "$APERTUS_FILTER_OUTPUT"
 --snapshot /scratch/project_465002751/.cache/huggingface/hub/datasets--swiss-ai--apertus-sft-mixture/snapshots/51998bcb2f80bc3ad1779bdfe5ebdc4d4df9f624
 --original-manifest "$ROOT/artifacts/datasets/curated/apertus-sft-backbone-v1/manifest.json"
 --policy "$SFT_BUILD_RECORD/filter-policy.json"
 --tokenizer "$ROOT/artifacts/tokenizers/apertus-8b-2509-qwen35-agentic-apertus-tokens-v2"
 --workers 16)
if [[ ${1:-} == --dry-run ]]; then
 printf 'Source preparation: '; printf '%q ' "${prepare[@]}"; printf '\n'
 printf 'Native render and Gigatoken pack: bash %q\n' "$SFT_BUILD_RECORD/native-build.sbatch"
 printf 'CPU only; 64 CPUs; 400G host memory; full 131072-token examples; no reasoning character cap\n'
 exit 0
fi
sha256sum --quiet -c "$SFT_BUILD_RECORD/runtime/SHA256SUMS"
"${prepare[@]}"
bash "$SFT_BUILD_RECORD/native-build.sbatch"
