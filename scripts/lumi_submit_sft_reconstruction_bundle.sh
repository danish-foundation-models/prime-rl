#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
stages=()
dry_run=false
for argument in "$@"; do
  case "$argument" in
    --dry-run) dry_run=true ;;
    backbone|openthoughts|tmax|agentic-code|math-v4|cuda-v1|terminal|open-swe|safety|nemotron-if-v2|deepdive|danish) stages+=("$argument") ;;
    *) echo "Unknown argument: $argument" >&2; exit 2 ;;
  esac
done
[[ -f "$SIF" ]] || { echo "Missing runtime image: $SIF" >&2; exit 1; }
export UV_CACHE_DIR="$ROOT/.cache/uv"
"$ROOT/bin/uv" run --offline --no-project --python 3.12 python \
  "$ROOT/prime-rl/tools/run_sft_reconstruction_bundle.py" --dry-run "${stages[@]}" > /dev/null
needs_firewall=false
[[ ${#stages[@]} == 0 ]] && needs_firewall=true
for stage in "${stages[@]}"; do
  case "$stage" in nemotron-if-v2|deepdive|danish) needs_firewall=true ;; esac
done
if "$needs_firewall" && [[ -z "${EUROEVAL_DECONTAMINATION_SHA256:-}" ]]; then
  export EUROEVAL_DECONTAMINATION_SHA256
  EUROEVAL_DECONTAMINATION_SHA256=$(cat "$ROOT/artifacts/reports/euroeval-firewall.sha256")
fi
mkdir -p "$ROOT/artifacts/logs/source-reconstruction"
args=(--account=project_465002751 --partition=small-g --nodes=1 --ntasks=1
      --cpus-per-task=7 --gpus-per-node=1 --mem=56G --time=24:00:00
      --job-name=sft-rebuild-bundle
      "--output=$ROOT/artifacts/logs/source-reconstruction/bundle-%j.log"
      "$ROOT/prime-rl/scripts/lumi_reconstruct_sft_bundle.sbatch" "${stages[@]}")
if "$dry_run"; then
  printf 'sbatch'; printf ' %q' "${args[@]}"; printf '\n'
else
  sbatch "${args[@]}"
fi
