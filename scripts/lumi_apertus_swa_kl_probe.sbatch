#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:00:00
#SBATCH --job-name=apertus-swa-kl-probe
set -euo pipefail
B=/scratch/project_465002751/rasmus
RUNTIME=$B/tmp/apertus-sink4-20260909
MODEL=$B/artifacts/models/apertus-8b-2509-qwen35-agentic-apertus-tokens-init-v1
DATA=$B/artifacts/datasets/tokenized/apertus-8b-2509-sft-v7-r4-128k/chunk_00000
OUT=${1:?Pass a new artifact directory}
PROBE=$OUT/apertus_swa_kl_probe.py
[[ -f $PROBE && -f $MODEL/config.json && -f $DATA/state.json ]]
ARGS=(--model "$MODEL" --data "$DATA" --output "$OUT")
if [[ ${2:-} == --dry-run ]]; then
  printf 'Runtime: %s\nModel: %s\nData: %s\nOutput: %s\n' "$RUNTIME" "$MODEL" "$DATA" "$OUT"
  printf 'prepare; torchrun --standalone --nproc_per_node=8 run; summarize\n'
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
  "${SCRATCH_CMD[@]}" cleanup training "$SLURM_JOB_ID" "$scratch_path" "$scratch_token" "$scratch_dev" "$scratch_ino" || echo 'Scratch retained: ownership check refused cleanup' >&2
  exit "$status"
}
trap cleanup EXIT
export PRIME_RL_TMPDIR=$scratch_path
runtime_key=$(stat -Lc '%n:%s:%Y' "$SIF" | sha256sum | cut -c1-16)
TRITON_DIR=$B/.cache/prime-rl/triton/$runtime_key
mkdir -p "$TRITON_DIR"
RUN=(srun --ntasks=1 --cpu-bind=none "$RUNTIME/scripts/lumi_run_in_container.sh" env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "TRITON_CACHE_DIR=$TRITON_DIR")
"${RUN[@]}" python "$PROBE" prepare "${ARGS[@]}"
"${RUN[@]}" torchrun --standalone --nproc_per_node=8 "$PROBE" run "${ARGS[@]}"
"${RUN[@]}" python "$PROBE" summarize "${ARGS[@]}"
