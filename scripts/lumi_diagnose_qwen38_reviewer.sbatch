#!/usr/bin/env bash
#SBATCH --job-name=dfm10-qwen38-critic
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
ROOT=$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907
OUT=$ROOT/qwen38-critic-pilot
RUNTIME=$OUT/runtime
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
MODEL=/scratch/project_465002751/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
sha256sum --quiet -c "$OUT/pinned-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Qwen3.8-27B diagnostic: %s\nPin: %s\nRuntime: %s\nOne standard-g node; two TP4 replicas on 8 GCDs\nBF16 original weights/KV; FP32 SSM; compiled native Qwen3.5 architecture/qwen3 parser\n64K context;32K output;xhigh thinking preserved; temp1/top_p.95/top_k20/min_p0/presence0/repetition1\nUnchanged48 and24 gold suites run concurrently, same frozen v9 critic policy\nNo bulk collection, quality approval, or training admission\n' "$OUT" "$MODEL" "$SIF"
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} && -f "$OUT/staging/COMPLETE.json" && -f "$OUT/preflight.json" ]]
RUN=$OUT/job-$SLURM_JOB_ID
[[ ! -e "$RUN" ]]
CACHE=$BENCH/.cache/dfm10-qwen38-critic
IPC=$BENCH/tmp/q38-$SLURM_JOB_ID
mkdir -p "$RUN" "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor" "$IPC"
cp "$0" "$RUN/submitted-launcher.sbatch"
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
IFS=, read -r -a GPU_LIST <<< "$DEVICES"
[[ ${#GPU_LIST[@]} == 8 ]]
BIND=(-B /scratch/project_465002751:/scratch/project_465002751)
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "TMPDIR=$IPC" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false --env PYTHONNOUSERSITE=1 --env "PYTHONPATH=$RUNTIME:$BENCH/prime-rl/src")
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/preflight_qwen38_reviewer.py" --model "$MODEL" --runtime "$RUNTIME" --gold "$ROOT/calibration-v3.jsonl" --gold "$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl" --output "$RUN/preflight.json"
SERVER_PIDS=();CLIENT_PIDS=()
cleanup() {
  for pid in "${CLIENT_PIDS[@]}" "${SERVER_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT TERM INT
for replica in 0 1; do
  SELECTED=$(IFS=,; printf '%s' "${GPU_LIST[*]:replica*4:4}")
  PORT=$((8095 + replica))
  printf 'job=%s node=%s tp=4 devices=%s port=%s max_model_len=65536 max_num_seqs=24 max_num_batched_tokens=8192 load_strategy=prefetch mamba_ssm_cache_dtype=float32 compiled=true\n' "$SLURM_JOB_ID" "$(hostname)" "$SELECTED" "$PORT" >"$RUN/server-$replica.spec"
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$SELECTED" "$SIF" "${UV[@]}" /opt/venv/bin/vllm serve "$MODEL" \
    --served-model-name dfm10-quality-qwen38-27b --host 127.0.0.1 --port "$PORT" \
    --dtype bfloat16 --tensor-parallel-size 4 --max-model-len 65536 --max-num-seqs 24 \
    --max-num-batched-tokens 8192 --gpu-memory-utilization 0.90 \
    --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --attention-backend TRITON_ATTN \
    --enable-prefix-caching --language-model-only --reasoning-parser qwen3 \
    --safetensors-load-strategy prefetch >"$RUN/vllm-$replica.log" 2>&1 &
  SERVER_PIDS+=("$!")
done
for replica in 0 1; do
  PORT=$((8095 + replica))
  for ((i=0;i<180;i++)); do
    if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$RUN/models-$replica.json" 2>/dev/null; then break; fi
    kill -0 "${SERVER_PIDS[replica]}" || { tail -n 80 "$RUN/vllm-$replica.log"; exit 1; }
    sleep 10
  done
  curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null
  GOLD=$ROOT/calibration-v3.jsonl;SUITE=calibration48
  if [[ "$replica" == 1 ]]; then GOLD=$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl;SUITE=heldout24; fi
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/review_dfm10_candidates.py" \
    --root "$ROOT" --output "$RUN/$SUITE" --url "http://127.0.0.1:$PORT/v1" \
    --model dfm10-quality-qwen38-27b --tokenizer "$MODEL" --judge-id qwen38-27b \
    --calibration "$GOLD" --calibration-only --structured-output --max-model-len 65536 \
    --max-tokens 32768 --concurrency 24 >"$RUN/$SUITE.log" 2>&1 &
  CLIENT_PIDS+=("$!")
done
STATUS=0
for pid in "${CLIENT_PIDS[@]}"; do wait "$pid" || STATUS=$?; done
for replica in 0 1; do curl -fsS "http://127.0.0.1:$((8095+replica))/metrics" >"$RUN/metrics-$replica.txt" || true; done
printf '{"client_exit_status":%s,"scope":"unchanged72_gold_only_diagnostic","training_admitted":false}\n' "$STATUS" >"$RUN/DIAGNOSTIC_COMPLETE.json"
exit "$STATUS"
