#!/usr/bin/env bash
#SBATCH --job-name=dfm10-ultra-critic
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
export BENCH=/scratch/project_465002751/rasmus
ROOT=$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907
OUT=$ROOT/nemotron-ultra-feasibility
export SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
export MODEL=/scratch/project_465002751/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/snapshots/77df655d5e9f8362164ed14dd8b48f8bce657498
export RUNTIME=$OUT/runtime
sha256sum --quiet -c "$OUT/pinned-pilot-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Ultra pilot: %s\nModel pin: %s\nSIF: %s\n3 standard-g nodes,24 GCDs, TP8 x PP3,108layers ->36/stage (16MoE+16Mamba+4attention each)\nNative mp/headless; no Ray needed\nBF16 weights/KV; FP32 SSM;64Kctx/16Koutput; no quantization\nExpected weights225 shards,1121055890600 bytes; stage completion required before inference\nDiagnostic only: unchanged48gold +24heldout\nThis dry-run does not submit or load weights.\n' "$OUT" "$MODEL" "$SIF"
  exit 0
fi
[[ ${SLURM_JOB_NUM_NODES:-0} == 3 ]]
[[ -f "$OUT/staging/COMPLETE.json" ]]
export RUN=$OUT/job-${SLURM_JOB_ID:?}
[[ ! -e "$RUN" ]]
mkdir -p "$RUN"
mapfile -t HOSTS < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=${HOSTS[0]}
CACHE=$BENCH/.cache/dfm10-nemotron-ultra
mkdir -p "$CACHE/uv" "$BENCH/tmp/ultra-client"
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "UV_CACHE_DIR=$CACHE/uv" --env "TMPDIR=$BENCH/tmp/ultra-client" --env "PYTHONPATH=$RUNTIME" --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=4)
singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/preflight_nemotron_reviewer.py" --model "$MODEL" --runtime "$RUNTIME" --gold "$ROOT/calibration-v3.jsonl" --gold "$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl" --output "$RUN/preflight.json"
SERVICE_PID=''
cleanup() {
  if [[ -n "$SERVICE_PID" ]]; then kill "$SERVICE_PID" 2>/dev/null || true; fi
  wait || true
}
trap cleanup EXIT TERM INT
srun --kill-on-bad-exit=1 --nodes=3 --ntasks=3 --ntasks-per-node=1 --cpus-per-task=56 \
  --output="$RUN/node-%t.log" --error="$RUN/node-%t.err" bash "$RUNTIME/lumi_nemotron_ultra_reviewer_node.sh" &
SERVICE_PID=$!
for ((i=0;i<360;i++)); do
  if curl -fsS "http://$MASTER_ADDR:8098/v1/models" >"$RUN/models.json" 2>/dev/null; then break; fi
  kill -0 "$SERVICE_PID" || { printf 'Distributed Ultra service exited before readiness\n' >&2; exit 1; }
  sleep 10
done
curl -fsS "http://$MASTER_ADDR:8098/v1/models" >/dev/null
for suite in calibration48 heldout24; do
  GOLD=$ROOT/calibration-v3.jsonl
  if [[ "$suite" == heldout24 ]]; then GOLD=$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl; fi
  singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/review_dfm10_candidates.py" \
    --root "$ROOT" --output "$RUN/$suite" --url "http://$MASTER_ADDR:8098/v1" --model dfm10-quality-nemotron-ultra \
    --tokenizer "$MODEL" --judge-id nemotron3-ultra-550b --calibration "$GOLD" --calibration-only \
    --structured-output --max-model-len 65536 --max-tokens 16000 --concurrency 16 >"$RUN/$suite.log" 2>&1
done
printf 'Unchanged72case diagnostic complete; no quality or training approval.\n' >"$RUN/DIAGNOSTIC_COMPLETE"
