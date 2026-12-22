#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=384G
#SBATCH --time=04:00:00
#SBATCH --job-name=apertus-swa-distill
set -euo pipefail
B=/scratch/project_465002751/rasmus
ROOT=$1
MODE=$2
RUNTIME=$B/tmp/apertus-sink4-20260909
MODEL=$B/artifacts/models/apertus-8b-2509-qwen35-agentic-apertus-tokens-init-v1
DATA=$B/artifacts/datasets/tokenized/apertus-8b-2509-sft-v7-r4-128k
TOOL=$ROOT/apertus_swa_distill.py
[[ -f $TOOL && -f $MODEL/config.json && -f $DATA/_READY ]]
case $MODE in smoke|pilot) ;; *) echo 'Mode must be smoke or pilot' >&2; exit 2;; esac
if [[ ${3:-} == --dry-run ]]; then
  printf 'Runtime=%s\nModel=%s\nData=%s\nRoot=%s\nMode=%s\n' "$RUNTIME" "$MODEL" "$DATA" "$ROOT" "$MODE"
  if [[ $MODE == smoke ]]; then
    printf '8 ranks; align 2 steps, KL 2 steps; 16K/32K smoke; fp32 optimizer/reduction\n'
  else
    printf '8 ranks; align 8 steps, KL 32 steps; native RoPE 64K; fp32 optimizer/reduction\n'
  fi
  exit 0
fi
export SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
export SINGULARITY_BINDPATH=/pfs/lustrep4/scratch/project_465002751:/pfs/lustrep4/scratch/project_465002751,/pfs/lustrep4/scratch/project_465002751:/scratch/project_465002751
export UV_CACHE_DIR=$B/.cache/uv
SCRATCH_CMD=("$B/bin/uv" run --offline --no-project --python /usr/bin/python3.11 python "$B/post/scripts/job_scratch.py")
identity=$("${SCRATCH_CMD[@]}" create training "$SLURM_JOB_ID")
read -r scratch_path scratch_token scratch_dev scratch_ino <<< "$identity"
readonly scratch_path scratch_token scratch_dev scratch_ino
cleanup() {
  status=$?
  "${SCRATCH_CMD[@]}" cleanup training "$SLURM_JOB_ID" "$scratch_path" "$scratch_token" "$scratch_dev" "$scratch_ino" || echo 'Scratch retained: ownership validation refused cleanup' >&2
  exit "$status"
}
trap cleanup EXIT
export PRIME_RL_TMPDIR=$scratch_path
runtime_key=$(stat -Lc '%n:%s:%Y' "$SIF" | sha256sum | cut -c1-16)
TRITON_DIR=$B/.cache/prime-rl/triton/$runtime_key
mkdir -p "$TRITON_DIR"
RUN=(srun --ntasks=1 --cpu-bind=none "$RUNTIME/scripts/lumi_run_in_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NCCL_NET=Socket NCCL_IB_DISABLE=1 NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 "TRITON_CACHE_DIR=$TRITON_DIR")
ARGS=(--root "$ROOT" --model "$MODEL" --data "$DATA")
if [[ $MODE == smoke ]]; then
  srun --ntasks=1 --cpu-bind=none "$B/prime-rl/scripts/lumi_run_in_container.sh" env -u USERNAME_CI pytest "$ROOT/test_apertus.py" -q
  if [[ -f $ROOT/data.pt && -f $ROOT/data-manifest.json ]]; then
    for layout in teacher all_swa uniform8 uniform12; do [[ -f $ROOT/models/$layout/config.json ]]; done
  else
    "${RUN[@]}" python "$TOOL" prepare "${ARGS[@]}"
  fi
  "${RUN[@]}" torchrun --standalone --nproc_per_node=8 "$TOOL" train "${ARGS[@]}" --layout all_swa --smoke
else
  [[ -f $ROOT/all_swa-smoke/COMPLETE ]]
  case $SLURM_ARRAY_TASK_ID in 0) LAYOUT=all_swa;; 1) LAYOUT=uniform8;; 2) LAYOUT=uniform12;; *) exit 2;; esac
  "${RUN[@]}" torchrun --standalone --nproc_per_node=8 "$TOOL" train "${ARGS[@]}" --layout "$LAYOUT"
fi
