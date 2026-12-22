#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
STAGE=${1:?Usage: submit_sft_reconstruction.sh STAGE [--dry-run]}
case "$STAGE" in
  backbone|openthoughts|tmax|agentic-code|math-v4|cuda-v1|terminal|open-swe|safety|nemotron-if-v2|deepdive|danish) ;;
  *) echo "Unknown reconstruction stage: $STAGE" >&2; exit 2 ;;
esac
[[ -f "$SIF" ]] || { echo "Missing runtime image: $SIF" >&2; exit 1; }
mkdir -p "$ROOT/artifacts/logs/source-reconstruction"
args=(--account=project_465002751 --partition=small-g --nodes=1 --ntasks=1 --gpus-per-node=1
      --cpus-per-task=7 --mem=56G --time=24:00:00
      "--job-name=sft-rebuild-$STAGE"
      "--output=$ROOT/artifacts/logs/source-reconstruction/$STAGE-%j.log"
      "$ROOT/prime-rl/scripts/lumi_reconstruct_sft_sources.sbatch" "$STAGE")
if [[ "${2:-}" == --dry-run ]]; then
  printf 'sbatch'; printf ' %q' "${args[@]}"; printf '\n'
  exit 0
fi
[[ $# == 1 ]] || { echo 'Unexpected arguments' >&2; exit 2; }
sbatch "${args[@]}"
