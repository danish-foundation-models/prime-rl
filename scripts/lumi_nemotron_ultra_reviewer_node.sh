#!/usr/bin/env bash
set -euo pipefail
: "${BENCH:?}" "${SIF:?}" "${MODEL:?}" "${RUNTIME:?}" "${RUN:?}" "${MASTER_ADDR:?}"
RANK=${SLURM_PROCID:?}
CACHE=$BENCH/.cache/dfm10-nemotron-ultra
IPC_TMP=$BENCH/tmp/ultra-$SLURM_JOB_ID-$RANK
mkdir -p "$CACHE/uv" "$CACHE/triton" "$CACHE/vllm" "$CACHE/xdg" "$CACHE/inductor" "$IPC_TMP"
DEVICES=${ROCR_VISIBLE_DEVICES:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}
unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
ENV=(--env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "HIP_VISIBLE_DEVICES=$DEVICES" --env "TMPDIR=$IPC_TMP" --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TRITON_CACHE_DIR=$CACHE/triton" --env "VLLM_CACHE_ROOT=$CACHE/vllm" --env "TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor" --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false --env PYTHONNOUSERSITE=1 --env "PYTHONPATH=$RUNTIME:$BENCH/prime-rl/src" --env FI_PROVIDER=cxi --env FI_CXI_DISABLE_HMEM=1 --env GLOO_SOCKET_IFNAME=hsn0 --env NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3 --env NCCL_NET_GDR_LEVEL=3 --env NCCL_DEBUG=WARN --env TORCH_NCCL_ASYNC_ERROR_HANDLING=1)
EXTRA=()
if (( RANK > 0 )); then EXTRA+=(--headless); fi
exec singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 "${ENV[@]}" "$SIF" "$BENCH/bin/uv" run --offline --no-project --python /opt/venv/bin/python /opt/venv/bin/vllm serve "$MODEL" \
  --served-model-name dfm10-quality-nemotron-ultra --host 0.0.0.0 --port 8098 \
  --distributed-executor-backend mp --data-parallel-backend mp --nnodes 3 --node-rank "$RANK" \
  --master-addr "$MASTER_ADDR" --master-port 29701 --tensor-parallel-size 8 --pipeline-parallel-size 3 \
  --dtype bfloat16 --max-model-len 65536 --max-num-seqs 16 --max-num-batched-tokens 4096 \
  --gpu-memory-utilization 0.90 --mamba-block-size 1024 --mamba-ssm-cache-dtype float32 \
  --kv-cache-dtype auto --attention-backend TRITON_ATTN --enable-prefix-caching --language-model-only \
  --reasoning-parser nemotron_v3 --safetensors-load-strategy lazy "${EXTRA[@]}"
