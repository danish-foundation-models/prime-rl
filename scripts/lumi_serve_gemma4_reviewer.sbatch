#!/usr/bin/env bash
#SBATCH --job-name=dfm10-gemma4-review
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
MODEL=/scratch/project_465002183/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/145dc2508c480a64b47242f160d286cff94a2343
SERVICE_DIR=${SERVICE_DIR:-$BENCH/artifacts/training/dfm10-gemma4-review-service-20260908}
PINNED_FILES=${PINNED_FILES:-$BENCH/artifacts/training/dfm10-gemma4-review-pilot-tp2-20260908/pinned-files.sha256}
REPLICAS=${REPLICAS:-4}
PORT=${PORT:-8067}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
ENFORCE_EAGER=${ENFORCE_EAGER:-0}
CACHE=$BENCH/.cache/dfm10-gemma4-review-service
IPC_TMP=$BENCH/tmp/g4-review
[[ $((${#IPC_TMP} + 1 + 36)) -le 107 ]]
[[ "$REPLICAS" =~ ^[1-4]$ ]]
[[ "$ENFORCE_EAGER" == 0 || "$ENFORCE_EAGER" == 1 ]]
[[ -f "$SIF" && -f "$MODEL/config.json" ]]
sha256sum --quiet -c "$PINNED_FILES"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Service: %s\nModel: %s\nSIF: %s\nAllocation: standard-g, 8 GPUs, 56 CPUs, full-node memory, 4h default\nReplicas: %s\nTP per replica: 2\nModel context: %s\nMaximum sequences: %s\nBatched tokens: %s\nGPU memory fraction: %s\nEnforce eager: %s\nAttention: TRITON_ATTN\nReasoning parser: gemma4\nIPC temp path: %s (UUID socket fits 107 bytes)\nBF16 weights and KV, no quantization; shared prefetch loading\nService only; clients, calibration and admission policies are independent\n' "$SERVICE_DIR" "$MODEL" "$SIF" "$REPLICAS" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS" "$GPU_MEMORY_UTILIZATION" "$ENFORCE_EAGER" "$IPC_TMP"
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} ]]
RUN_DIR=$SERVICE_DIR/job-$SLURM_JOB_ID
[[ ! -e "$RUN_DIR" ]]
mkdir -p "$RUN_DIR" "$IPC_TMP" "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor"
cp "$0" "$RUN_DIR/submitted-launcher.sbatch"
export HF_HOME=/scratch/project_465002751/.cache/huggingface
DEVICES=${GPU_DEVICES:-${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
IFS=, read -r -a GPU_LIST <<< "$DEVICES"
[[ ${#GPU_LIST[@]} -ge $((2 * REPLICAS)) ]]
BIND=(-B /scratch/project_465002751:/scratch/project_465002751 -B /scratch/project_465002183:/scratch/project_465002183:ro)
ENV=(--env "HF_HOME=$HF_HOME" --env "TMPDIR=$IPC_TMP" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env "PYTHONPATH=$BENCH/prime-rl/src:$BENCH/post/scripts" --env PYTHONNOUSERSITE=1)
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
EXTRA=()
if [[ "$ENFORCE_EAGER" == 1 ]]; then EXTRA+=(--enforce-eager); fi
SERVER_PIDS=()
cleanup() {
  for pid in "${SERVER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT TERM INT
for ((replica=0;replica<REPLICAS;replica++)); do
  SELECTED=$(IFS=,; printf '%s' "${GPU_LIST[*]:replica*2:2}")
  SERVER_PORT=$((PORT + replica))
  printf 'job=%s node=%s model=%s sif=%s replica=%s tp=2 allocated_devices=%s hip_devices=%s port=%s max_model_len=%s max_num_seqs=%s eager=%s load_strategy=prefetch gpu_memory_utilization=%s max_num_batched_tokens=%s attention_backend=TRITON_ATTN reasoning_parser=gemma4\n' "$SLURM_JOB_ID" "$(hostname)" "$MODEL" "$SIF" "$replica" "$DEVICES" "$SELECTED" "$SERVER_PORT" "$MAX_MODEL_LEN" "$MAX_NUM_SEQS" "$ENFORCE_EAGER" "$GPU_MEMORY_UTILIZATION" "$MAX_NUM_BATCHED_TOKENS" >"$RUN_DIR/server-$replica.spec"
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$SELECTED" "$SIF" "${UV[@]}" /opt/venv/bin/vllm serve "$MODEL" \
    --served-model-name dfm10-quality-gemma4-31b --host 127.0.0.1 --port "$SERVER_PORT" \
    --dtype bfloat16 --tensor-parallel-size 2 --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --enable-prefix-caching --language-model-only --reasoning-parser gemma4 \
    --safetensors-load-strategy prefetch --attention-backend TRITON_ATTN "${EXTRA[@]}" >"$RUN_DIR/vllm-$replica.log" 2>&1 &
  SERVER_PIDS+=("$!")
done
for ((replica=0;replica<REPLICAS;replica++)); do
  SERVER_PORT=$((PORT + replica))
  for ((i=0;i<180;i++)); do
    if curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >"$RUN_DIR/models-$replica.json" 2>/dev/null; then break; fi
    kill -0 "${SERVER_PIDS[replica]}" || { tail -n 80 "$RUN_DIR/vllm-$replica.log"; exit 1; }
    sleep 10
  done
  curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >/dev/null
  printf '%s %s %s 2\n' "$SLURM_JOB_ID" "$(hostname)" "$SERVER_PORT" >"$RUN_DIR/service-$replica.ready"
done
# Clients run as separate owned Slurm steps; their failures cannot end the service.
wait -n "${SERVER_PIDS[@]}"
