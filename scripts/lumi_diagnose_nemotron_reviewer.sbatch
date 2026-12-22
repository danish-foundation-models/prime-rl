#!/usr/bin/env bash
#SBATCH --job-name=dfm10-nemotron-critic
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
OUT=$ROOT/nemotron-critic-pilot
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
MODEL=/scratch/project_465002751/.cache/huggingface/hub/models--nvidia--NVIDIA-Nemotron-3-Super-120B-A12B-BF16/snapshots/d51eab0d1f979ebc26b546e634a04f450d99158e
RUNTIME=$OUT/runtime
GOLD48=$ROOT/calibration-v3.jsonl
GOLD24=$ROOT/semantic-v6/manual-heldout-tools/evaluation_gold.jsonl
PORT=8097
CACHE=$BENCH/.cache/dfm10-nemotron-critic
IPC_TMP=$BENCH/tmp/nemo-critic
sha256sum --quiet -c "$OUT/pinned-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Pilot: %s\nModel: %s\nSIF: %s\nNative model/parser: NemotronHForCausalLM/nemotron_v3\nOne 8-GCD node; TP8; BF16 weights/KV; FP32 SSM; 64K context; 16K output; concurrency16\nGold: unchanged48 + unchanged24; temperature1.0/top_p0.95\nFrozen runtime: %s\nNo bulk review or quality approval\n' "$OUT" "$MODEL" "$SIF" "$RUNTIME"
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} ]]
RUN=$OUT/job-$SLURM_JOB_ID
[[ ! -e "$RUN" ]]
mkdir -p "$RUN" "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor" "$IPC_TMP"
cp "$0" "$RUN/submitted-launcher.sbatch"
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
BIND=(-B /scratch/project_465002751:/scratch/project_465002751 -B /scratch/project_465002183:/scratch/project_465002183:ro)
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "TMPDIR=$IPC_TMP" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false --env PYTHONNOUSERSITE=1 --env "PYTHONPATH=$RUNTIME:$BENCH/prime-rl/src")
UV=($BENCH/bin/uv run --offline --no-project --python /opt/venv/bin/python)
singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/preflight_nemotron_reviewer.py" --model "$MODEL" --runtime "$RUNTIME" --gold "$GOLD48" --gold "$GOLD24" --output "$RUN/preflight.json"
SERVICE_PID=''
cleanup() {
  if [[ -n "$SERVICE_PID" ]]; then kill "$SERVICE_PID" 2>/dev/null || true; fi
  wait || true
}
trap cleanup EXIT TERM INT
singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" --env "HIP_VISIBLE_DEVICES=$DEVICES" "$SIF" "${UV[@]}" /opt/venv/bin/vllm serve "$MODEL" \
  --served-model-name dfm10-quality-nemotron-super --host 127.0.0.1 --port "$PORT" \
  --dtype bfloat16 --tensor-parallel-size 8 --max-model-len 65536 --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --gpu-memory-utilization 0.90 --mamba-block-size 1024 \
  --mamba-ssm-cache-dtype float32 --kv-cache-dtype auto --attention-backend TRITON_ATTN \
  --enable-prefix-caching --language-model-only --reasoning-parser nemotron_v3 \
  --safetensors-load-strategy prefetch >"$RUN/vllm.log" 2>&1 &
SERVICE_PID=$!
for ((i=0;i<180;i++)); do
  if curl -fsS "http://127.0.0.1:$PORT/v1/models" >"$RUN/models.json" 2>/dev/null; then break; fi
  kill -0 "$SERVICE_PID" || { tail -n 80 "$RUN/vllm.log"; exit 1; }
  sleep 10
done
curl -fsS "http://127.0.0.1:$PORT/v1/models" >/dev/null
for suite in calibration48 heldout24; do
  GOLD=$GOLD48
  if [[ "$suite" == heldout24 ]]; then GOLD=$GOLD24; fi
  singularity exec --cleanenv "${BIND[@]}" "${ENV[@]}" "$SIF" "${UV[@]}" python "$RUNTIME/review_dfm10_candidates.py" \
    --root "$ROOT" --output "$RUN/$suite" --url "http://127.0.0.1:$PORT/v1" \
    --model dfm10-quality-nemotron-super --tokenizer "$MODEL" --judge-id nemotron3-super-120b \
    --calibration "$GOLD" --calibration-only --structured-output --max-model-len 65536 \
    --max-tokens 16000 --concurrency 16 >"$RUN/$suite.log" 2>&1
done
printf 'Both diagnostic suites completed; inspect confusion matrices before any further use.\n' >"$RUN/DIAGNOSTIC_COMPLETE"
