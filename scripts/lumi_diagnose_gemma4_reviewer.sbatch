#!/usr/bin/env bash
#SBATCH --job-name=dfm10-gemma4-pilot
#SBATCH --account=project_465002751
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=28
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
MODEL=/scratch/project_465002183/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/145dc2508c480a64b47242f160d286cff94a2343
PILOT_DIR=${PILOT_DIR:-$BENCH/artifacts/training/dfm10-gemma4-review-pilot-20260908}
PORT=${PORT:-8067}
TP_SIZE=${TP_SIZE:-4}
[[ "$TP_SIZE" == 2 || "$TP_SIZE" == 4 ]]
CACHE=$BENCH/.cache/dfm10-gemma4-pilot
[[ -f "$SIF" && -f "$MODEL/config.json" && -f "$PILOT_DIR/preflight.json" ]]
sha256sum --quiet -c "$PILOT_DIR/pinned-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Pilot: %s\nModel: %s\nSIF: %s\nDefault allocation: small-g, 4 GPUs, 28 CPUs, 200 GiB, 4 hours; sbatch overrides permitted\nTP: %s\nContext: 65536\nBF16, no quantization, eager execution, native Gemma template and gemma4 reasoning parser\nAttention: TRITON_ATTN\nSequence cap: 64\nBatched tokens: 8192\nGPU memory fraction: 0.90\nCalibration: Esbjerg single case, then all 48 frozen v3 fixtures with frozen v4 payload\nNo bulk review or training admission\n' "$PILOT_DIR" "$MODEL" "$SIF" "$TP_SIZE"
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} ]]
RUN_DIR=$PILOT_DIR/job-$SLURM_JOB_ID
[[ ! -e "$RUN_DIR" ]]
mkdir -p "$RUN_DIR" "$CACHE/tmp" "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor"
cp "$0" "$RUN_DIR/submitted-launcher.sbatch"
export HF_HOME=/scratch/project_465002751/.cache/huggingface
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
IFS=, read -r -a GPU_LIST <<< "$DEVICES"
[[ ${#GPU_LIST[@]} -ge $TP_SIZE ]]
SELECTED=$(IFS=,; printf '%s' "${GPU_LIST[*]:0:TP_SIZE}")
BIND=(-B /scratch/project_465002751:/scratch/project_465002751 -B /scratch/project_465002183:/scratch/project_465002183:ro)
ENV=(--env "HF_HOME=$HF_HOME" --env "TMPDIR=$CACHE/tmp" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env "PYTHONPATH=$BENCH/prime-rl/src:$PILOT_DIR/runtime" --env PYTHONNOUSERSITE=1)
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
SERVER_PID=
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then kill "$SERVER_PID" 2>/dev/null || true; fi
  wait || true
}
trap cleanup EXIT TERM INT
printf 'job=%s node=%s model=%s sif=%s tp=%s allocated_devices=%s hip_devices=%s port=%s max_model_len=65536 max_num_seqs=64 eager=1 load_strategy=prefetch gpu_memory_utilization=0.90 max_num_batched_tokens=8192 attention_backend=TRITON_ATTN reasoning_parser=gemma4\n' "$SLURM_JOB_ID" "$(hostname)" "$MODEL" "$SIF" "$TP_SIZE" "$DEVICES" "$SELECTED" "$PORT" >"$RUN_DIR/server.spec"
singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$SELECTED" "$SIF" "${UV[@]}" /opt/venv/bin/vllm serve "$MODEL" \
  --served-model-name dfm10-quality-gemma4-31b --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size "$TP_SIZE" --max-model-len 65536 \
  --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-num-batched-tokens 8192 \
  --enable-prefix-caching --language-model-only --reasoning-parser gemma4 \
  --safetensors-load-strategy prefetch --enforce-eager --attention-backend TRITON_ATTN >"$RUN_DIR/vllm.log" 2>&1 &
SERVER_PID=$!
for ((i=0;i<180;i++)); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$RUN_DIR/models.json" 2>/dev/null; then break; fi
  kill -0 "$SERVER_PID" || { tail -n 80 "$RUN_DIR/vllm.log"; exit 1; }
  sleep 10
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null
printf '%s %s %s\n' "$SLURM_JOB_ID" "$(hostname)" "$PORT" >"$RUN_DIR/service.ready"
run_calibration() {
  local fixture=$1 output=$2 concurrency=$3
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" "$SIF" "${UV[@]}" python "$PILOT_DIR/runtime/review_dfm10_candidates.py" \
    --root "$PILOT_DIR" --output "$output" --url "http://127.0.0.1:$PORT/v1" \
    --model dfm10-quality-gemma4-31b --tokenizer "$MODEL" --calibration "$fixture" \
    --calibration-only --concurrency "$concurrency" --max-model-len 65536 --max-tokens 8192
}
# Each phase is diagnostic; the full calibration runs even if the single case fails.
set +e
run_calibration "$PILOT_DIR/calibration-esbjerg.jsonl" "$RUN_DIR/esbjerg" 1 >"$RUN_DIR/esbjerg.log" 2>&1
SINGLE_STATUS=$?
run_calibration "$PILOT_DIR/calibration-v3.jsonl" "$RUN_DIR/calibration" 48 >"$RUN_DIR/calibration.log" 2>&1
FULL_STATUS=$?
set -e
printf '{"single_case_exit_code":%s,"full_calibration_exit_code":%s,"training_admitted":false,"bulk_review_started":false}\n' "$SINGLE_STATUS" "$FULL_STATUS" >"$RUN_DIR/PILOT_COMPLETE.json"
exit "$FULL_STATUS"
