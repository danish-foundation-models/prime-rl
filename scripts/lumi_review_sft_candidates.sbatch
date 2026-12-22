#!/usr/bin/env bash
#SBATCH --job-name=dfm10-quality-review
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
REVIEW_ROOT=${REVIEW_ROOT:-$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907}
MODEL=${MODEL:-/scratch/project_465002183/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B/snapshots/dc4d348443bc740c68e2d77492492c11606384d5}
PORT=${PORT:-8037}
SERVICE_DIR=${SERVICE_DIR:-$REVIEW_ROOT/review-service}
REPLICAS=${REPLICAS:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-65536}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-128}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
ENFORCE_EAGER=${ENFORCE_EAGER:-0}
LOAD_STRATEGY=${LOAD_STRATEGY:-eager}
MAMBA_SSM_CACHE_DTYPE=${MAMBA_SSM_CACHE_DTYPE:-auto}
CACHE=$BENCH/.cache/dfm10-quality-review
[[ "$REPLICAS" == 1 || "$REPLICAS" == 2 ]]
TP_SIZE=$((8 / REPLICAS))
[[ -f "$MODEL/config.json" && -f "$SIF" ]]
if [[ ${1:-} == --dry-run ]]; then
  printf 'Review root: %s\nModel: %s\nSIF: %s\nReplicas: %s\nTP per replica: %s\nContext: %s\nWeight loading: %s\nEager execution: %s\nSSM cache dtype: %s\nGPU memory utilization: %s\nMaximum sequences: %s\nBatched tokens: %s\n' "$REVIEW_ROOT" "$MODEL" "$SIF" "$REPLICAS" "$TP_SIZE" "$MAX_MODEL_LEN" "$LOAD_STRATEGY" "$ENFORCE_EAGER" "$MAMBA_SSM_CACHE_DTYPE" "$GPU_MEMORY_UTILIZATION" "$MAX_NUM_SEQS" "$MAX_NUM_BATCHED_TOKENS"
  exit 0
fi
mkdir -p "$SERVICE_DIR" "$CACHE/tmp" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor"
export HF_HOME=/scratch/project_465002751/.cache/huggingface
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
IFS=, read -r -a GPU_LIST <<< "$DEVICES"
[[ ${#GPU_LIST[@]} == 8 ]]
BIND=(-B /scratch/project_465002751:/scratch/project_465002751 -B /scratch/project_465002183:/scratch/project_465002183:ro)
ENV=(--env "HF_HOME=$HF_HOME" --env "TMPDIR=$CACHE/tmp" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env "PYTHONPATH=$BENCH/prime-rl/src:$BENCH/post/scripts" --env PYTHONNOUSERSITE=1)
EXTRA=()
if [[ "$ENFORCE_EAGER" == 1 ]]; then EXTRA+=(--enforce-eager); fi
if [[ "$MAMBA_SSM_CACHE_DTYPE" != auto ]]; then EXTRA+=(--mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE"); fi
SERVER_PIDS=()
cleanup() {
  for pid in "${SERVER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT TERM INT
for ((replica=0;replica<REPLICAS;replica++)); do
  SELECTED=$(IFS=,; printf '%s' "${GPU_LIST[*]:replica*TP_SIZE:TP_SIZE}")
  SERVER_PORT=$((PORT + replica))
  LOG=$SERVICE_DIR/vllm-${SLURM_JOB_ID}-${replica}.log
  printf '%s\n' "model=$MODEL sif=$SIF tp=$TP_SIZE hip_devices=$SELECTED port=$SERVER_PORT max_model_len=$MAX_MODEL_LEN max_num_seqs=$MAX_NUM_SEQS eager=$ENFORCE_EAGER load_strategy=$LOAD_STRATEGY ssm_cache_dtype=$MAMBA_SSM_CACHE_DTYPE gpu_memory_utilization=$GPU_MEMORY_UTILIZATION max_num_batched_tokens=$MAX_NUM_BATCHED_TOKENS" >"$SERVICE_DIR/server-${SLURM_JOB_ID}-${replica}.spec"
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$SELECTED" "$SIF" /opt/venv/bin/vllm serve "$MODEL" \
    --served-model-name dfm10-quality-qwen122b --host 127.0.0.1 --port "$SERVER_PORT" \
    --dtype bfloat16 --tensor-parallel-size "$TP_SIZE" --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
    --enable-prefix-caching --language-model-only --reasoning-parser qwen3 \
    --safetensors-load-strategy "$LOAD_STRATEGY" "${EXTRA[@]}" >"$LOG" 2>&1 &
  SERVER_PIDS+=("$!")
done
for ((replica=0;replica<REPLICAS;replica++)); do
  SERVER_PORT=$((PORT + replica))
  for ((i=0;i<180;i++)); do
    if curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >"$SERVICE_DIR/server-${SLURM_JOB_ID}-${replica}.models.json" 2>/dev/null; then break; fi
    kill -0 "${SERVER_PIDS[replica]}" || { tail -n 80 "$SERVICE_DIR/vllm-${SLURM_JOB_ID}-${replica}.log"; exit 1; }
    sleep 10
  done
  curl -fsS "http://127.0.0.1:$SERVER_PORT/v1/models" >/dev/null
  printf '%s\n' "$SLURM_JOB_ID $(hostname) $SERVER_PORT $TP_SIZE" >"$SERVICE_DIR/service-${SLURM_JOB_ID}-${replica}.ready"
done
# Client failures must not terminate colocated preprocessing or another replica.
# Clients are separately launched and resumed from their immutable review manifests.
wait -n "${SERVER_PIDS[@]}"
