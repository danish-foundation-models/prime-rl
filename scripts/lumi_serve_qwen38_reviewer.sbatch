#!/usr/bin/env bash
#SBATCH --job-name=dfm10-qwen38-service
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
ROOT=${REVIEW_ROOT:-$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907}
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
PINNED_MODEL=/scratch/project_465002751/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
MODEL=${MODEL:-$PINNED_MODEL}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-dfm10-quality-qwen38-27b}
SERVICE_DIR=${SERVICE_DIR:-$ROOT/qwen38-campaign-service}
REVIEW_RUNTIME=${REVIEW_RUNTIME:-$ROOT/qwen38-critic-pilot/runtime}
REPLICAS=${REPLICAS:-4}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-262144}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
PORT=${PORT:-8037}
LOAD_STRATEGY=${LOAD_STRATEGY:-prefetch}
[[ "$REPLICAS" == 4 || "$REPLICAS" == 2 ]]
[[ "$MAX_MODEL_LEN" =~ ^[0-9]+$ && "$MAX_MODEL_LEN" -le 262144 && "$MAX_MODEL_LEN" -ge 65536 ]]
[[ "$MAX_NUM_SEQS" =~ ^[0-9]+$ && "$MAX_NUM_SEQS" -gt 0 ]]
[[ "$(readlink -f "$MODEL")" == "$(readlink -f "$PINNED_MODEL")" ]]
[[ -f "$MODEL/config.json" && -f "$SIF" && -f "$ROOT/qwen38-critic-pilot/staging/COMPLETE.json" ]]
[[ "$LOAD_STRATEGY" == prefetch || "$LOAD_STRATEGY" == lazy ]]
TP_SIZE=$((8 / REPLICAS))
if [[ -n ${SERVICE_PIN_MANIFEST:-} ]]; then sha256sum --quiet -c "$SERVICE_PIN_MANIFEST"; fi
if [[ ${1:-} == --dry-run ]]; then
  printf 'Qwen3.8 service: %s\nModel: %s\nSIF: %s\nService-only; campaign owns clients, permit, partitions, deadline, continuation\nReplicas=%s TP=%s native_context=%s sequences_per_replica=%s batched_tokens=%s\nBF16 weights and attention KV; FP32 recurrent state; compiled native qwen3 parser\nWeight loading=%s GPU memory fraction=%s ports=%s..%s\nClient must pin xhigh/preserve_thinking and32768 output tokens independently\nNo model quantization or image patches\n' "$SERVICE_DIR" "$MODEL" "$SIF" "$REPLICAS" "$TP_SIZE" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS" "$LOAD_STRATEGY" "$GPU_MEMORY_UTILIZATION" "$PORT" "$((PORT+REPLICAS-1))"
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} ]]
CACHE=$BENCH/.cache/dfm10-qwen38-critic
IPC=$BENCH/tmp/q38-${SLURM_JOB_ID}
mkdir -p "$SERVICE_DIR" "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor" "$IPC"
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
IFS=, read -r -a GPU_LIST <<< "$DEVICES"
[[ ${#GPU_LIST[@]} == 8 ]]
BIND=(-B /scratch/project_465002751:/scratch/project_465002751)
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "TMPDIR=$IPC" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false --env PYTHONNOUSERSITE=1 --env "PYTHONPATH=$REVIEW_RUNTIME:$BENCH/prime-rl/src")
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
SERVER_PIDS=()
cleanup() {
  for pid in "${SERVER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT TERM INT
for ((replica=0;replica<REPLICAS;replica++)); do
  SELECTED=$(IFS=,; printf '%s' "${GPU_LIST[*]:replica*TP_SIZE:TP_SIZE}")
  SERVER_PORT=$((PORT+replica))
  printf 'job=%s node=%s model=%s tp=%s devices=%s port=%s max_model_len=%s max_num_seqs=%s max_num_batched_tokens=%s load_strategy=%s weights=bfloat16 kv=auto mamba_ssm_cache_dtype=float32 compiled=true gpu_memory_utilization=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$MODEL" "$TP_SIZE" "$SELECTED" "$SERVER_PORT" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS" "$LOAD_STRATEGY" "$GPU_MEMORY_UTILIZATION" >"$SERVICE_DIR/server-${SLURM_JOB_ID}-${replica}.spec"
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$SELECTED" "$SIF" "${UV[@]}" /opt/venv/bin/vllm serve "$MODEL" \
    --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "$SERVER_PORT" \
    --dtype bfloat16 --tensor-parallel-size "$TP_SIZE" --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --mamba-ssm-cache-dtype float32 \
    --kv-cache-dtype auto --attention-backend TRITON_ATTN --enable-prefix-caching \
    --language-model-only --reasoning-parser qwen3 --safetensors-load-strategy "$LOAD_STRATEGY" \
    >"$SERVICE_DIR/vllm-${SLURM_JOB_ID}-${replica}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done
for ((replica=0;replica<REPLICAS;replica++)); do
  SERVER_PORT=$((PORT+replica))
  for ((i=0;i<360;i++)); do
    if curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >"$SERVICE_DIR/server-${SLURM_JOB_ID}-${replica}.models.json" 2>/dev/null; then break; fi
    kill -0 "${SERVER_PIDS[replica]}" || { tail -n 80 "$SERVICE_DIR/vllm-${SLURM_JOB_ID}-${replica}.log"; exit 1; }
    sleep 10
  done
  curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >/dev/null
  printf '%s %s %s %s\n' "$SLURM_JOB_ID" "$(hostname)" "$SERVER_PORT" "$TP_SIZE" >"$SERVICE_DIR/service-${SLURM_JOB_ID}-${replica}.ready"
done
wait -n "${SERVER_PIDS[@]}"
