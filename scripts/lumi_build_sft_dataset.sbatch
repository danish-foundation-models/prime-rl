#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --gpus-per-node=8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=400G
#SBATCH --time=08:00:00
#SBATCH --job-name=apertus-sft-build
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
: "${SFT_BUILD_CONFIG:?}" "${SFT_BUILD_RENDERED:?}" "${SFT_BUILD_PACKED:?}" "${SFT_BUILD_SCRIPTS:?}"
: "${SFT_BUILD_RECIPE_SHA256:?}" "${EUROEVAL_DECONTAMINATION_SHA256:?}" "${SFT_BUILD_RECORD:?}"
[[ $(sha256sum "$SFT_BUILD_CONFIG" | cut -d ' ' -f1) == "$SFT_BUILD_RECIPE_SHA256" ]]
[[ $(sha256sum "$ROOT/artifacts/decontamination/euroeval-da-frozen-v1.json" | cut -d ' ' -f1) == "$EUROEVAL_DECONTAMINATION_SHA256" ]]
TOKENIZER="$ROOT/artifacts/tokenizers/apertus-8b-2509-qwen35-agentic-apertus-tokens-v2"
run=(singularity exec --cleanenv --bind /scratch/project_465002751:/scratch/project_465002751
  --pwd "$ROOT/post" "$SIF" env
  POST_ARTIFACT_ROOT="$ROOT/artifacts" HF_HOME=/scratch/project_465002751/.cache/huggingface
  TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" UV_CACHE_DIR="$ROOT/.cache/uv"
  PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 RAYON_NUM_THREADS=64
  EUROEVAL_DECONTAMINATION_SHA256="$EUROEVAL_DECONTAMINATION_SHA256")
python=("$ROOT/bin/uv" run --no-project --python /opt/venv/bin/python python)
if [[ ${SFT_BUILD_PACK_ONLY:-0} != 1 ]]; then
  "${run[@]}" "${python[@]}" "$SFT_BUILD_SCRIPTS/render_sft_mixture.py" \
    --config "$SFT_BUILD_CONFIG" --output "$SFT_BUILD_RENDERED" --num-proc 32
fi
"${run[@]}" env PYTHONPATH="$ROOT/artifacts/wheels/gigatoken-native-sft-buffered-20260902/site" \
  "${python[@]}" "$SFT_BUILD_SCRIPTS/pack_rendered_sft_with_gigatoken.py" \
  --input "$SFT_BUILD_RENDERED" --output "$SFT_BUILD_PACKED" --tokenizer "$TOKENIZER" \
  --seq-len 131072 --batch-rows 50000 --audit-reasoning --invalid-reasoning-policy error
"${run[@]}" "${python[@]}" "$SFT_BUILD_SCRIPTS/report_sft_mixture.py" "$SFT_BUILD_PACKED" > "$SFT_BUILD_RECORD/mixture-report.json"
