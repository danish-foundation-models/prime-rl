#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --job-name=apertus-12global-io
set -euo pipefail
B=/scratch/project_465002751/rasmus
ROOT=$1
MODE=$2
RUNTIME=$B/tmp/apertus-sink4-20260909
PILOT=$B/artifacts/training/apertus-swa-distill-pilot-20260912-r8
DATA=$B/artifacts/datasets/tokenized/apertus-8b-2509-sft-v7-r4-128k
TOOL=$ROOT/apertus_swa_extend.py
[[ -f $TOOL && -f $PILOT/uniform12/distilled/COMMITTED && -f $DATA/_READY ]]
case $MODE in prepare|baseline|export|smoke-export) ;; *) exit 2;; esac
if [[ ${3:-} == --dry-run ]]; then
  printf 'Root=%s\nRuntime=%s\nMode=%s\n' "$ROOT" "$RUNTIME" "$MODE"
  echo 'CPU IO job; data preparation or model-only DCP -> HF export; 180 GiB host memory'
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
ARGS=(--root "$ROOT" --pilot "$PILOT" --data "$DATA")
case $MODE in
  prepare) "${RUN[@]}" python "$TOOL" prepare "${ARGS[@]}";;
  baseline) "${RUN[@]}" python "$TOOL" export "${ARGS[@]}" --checkpoint "$PILOT/uniform12/distilled" --output "$ROOT/baseline-hf";;
  smoke-export) "${RUN[@]}" python "$TOOL" export "${ARGS[@]}" --checkpoint "$ROOT/smoke/step-000002" --output "$ROOT/smoke-hf";;
  export) [[ -f $ROOT/continued/COMPLETE ]]; "${RUN[@]}" python "$TOOL" export "${ARGS[@]}" --checkpoint "$ROOT/continued/step-000256" --output "$ROOT/model-hf-64k";;
esac
