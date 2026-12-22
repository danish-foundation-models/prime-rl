#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
RECIPE="$ROOT/post/configs/data_recipe_apertus_8b_2509_qwen35_agentic_apertus_tokens_sft_v5.yaml"
ARTIFACTS="$ROOT/artifacts"
RENDERED="$ARTIFACTS/datasets/rendered/apertus-8b-2509-sft-v5-128k"
PACKED="$ARTIFACTS/datasets/tokenized/apertus-8b-2509-qwen35-agentic-apertus-tokens-v2-sft-v5-msl131072"
TOKENIZER="$ARTIFACTS/tokenizers/apertus-8b-2509-qwen35-agentic-apertus-tokens-v2"
mkdir -p "$ROOT/tmp" "$ROOT/.cache/xdg"
[[ $(sha256sum "$RECIPE" | cut -d ' ' -f1) == "${SFT_BUILD_RECIPE_SHA256:?recipe hash required}" ]] || { echo 'Recipe changed after submission' >&2; exit 1; }
[[ $(sha256sum "$ARTIFACTS/decontamination/euroeval-da-frozen-v1.json" | cut -d ' ' -f1) == "${EUROEVAL_DECONTAMINATION_SHA256:?firewall hash required}" ]] || { echo 'Firewall changed after submission' >&2; exit 1; }
run=(singularity exec --cleanenv --bind /scratch/project_465002751:/scratch/project_465002751 --pwd "$ROOT/post" "$SIF" env
  POST_ARTIFACT_ROOT="$ARTIFACTS" HF_HOME=/scratch/project_465002751/.cache/huggingface
  TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/.cache/xdg" UV_CACHE_DIR="$ROOT/.cache/uv"
  PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=7
  EUROEVAL_DECONTAMINATION_SHA256="$EUROEVAL_DECONTAMINATION_SHA256")
python=("$ROOT/bin/uv" run --no-project --python /opt/venv/bin/python python)
if [[ "${SFT_BUILD_PACK_ONLY:-0}" == 1 ]]; then
  "${run[@]}" "${python[@]}" - "$RENDERED/render_manifest.json" "$SFT_BUILD_RECIPE_SHA256" <<'PY_CHECK'
import json, sys
from pathlib import Path
manifest = json.loads(Path(sys.argv[1]).read_text())
if manifest["config_sha256"] != sys.argv[2]:
    raise RuntimeError("Existing rendered artifact does not match the submitted recipe")
print("Reusing completed rendered artifact; packer will verify tokenizer and row accounting", flush=True)
PY_CHECK
else
  "${run[@]}" "${python[@]}" scripts/render_sft_mixture.py --config "$RECIPE" --output "$RENDERED" --num-proc 7
fi
"${run[@]}" env PYTHONPATH="$ARTIFACTS/wheels/gigatoken-native-sft-buffered-20260902/site" \
  "${python[@]}" scripts/pack_rendered_sft_with_gigatoken.py \
  --input "$RENDERED" --output "$PACKED" --tokenizer "$TOKENIZER" \
  --seq-len 131072 --batch-rows 50000 --audit-reasoning --invalid-reasoning-policy quarantine
"${run[@]}" "${python[@]}" scripts/report_sft_mixture.py "$PACKED" > "$ARTIFACTS/reports/apertus-sft-v5-full-mixture.json"
printf 'Dataset ready: %s\n' "$PACKED"
