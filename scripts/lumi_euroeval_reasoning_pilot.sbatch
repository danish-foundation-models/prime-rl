#!/usr/bin/env bash
#SBATCH --job-name=euroeval-reason-pilot
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
RUN_DIR=${RUN_DIR:?Set RUN_DIR to the prepared SDG pilot run}
RUNTIME=$RUN_DIR/runtime
export SERVICE_DIR=$RUN_DIR/service
export REVIEW_RUNTIME=$RUNTIME/dfm-sdg
export SERVED_MODEL_NAME=euroeval-qwen38-27b
export REPLICAS=4 MAX_MODEL_LEN=65536 MAX_NUM_SEQS=16 PORT=8137
[[ -f "$SIF" && -f "$RUN_DIR/outputs/preflight.json" && -f "$RUNTIME/SHA256SUMS" ]]
(cd "$RUNTIME" && sha256sum --quiet -c SHA256SUMS)
if [[ ${1:-} == --dry-run ]]; then
  printf 'Danish EuroEval paired pilot\nRun: %s\nSIF: %s\n1 node, 8 GCDs, four TP2 Qwen3.8-27B replicas, 64K context, 8-hour limit\n32 examples per dataset; both methods; same-teacher advisory review\n' "$RUN_DIR" "$SIF"
  bash "$RUNTIME/lumi_serve_qwen38_reviewer.sbatch" --dry-run
  exit 0
fi
[[ -n ${SLURM_JOB_ID:-} ]]
# Only one allocation may serve/write this run. flock is held through cleanup.
exec 9>"$RUN_DIR/allocation.lock"
flock -n 9
mkdir -p "$SERVICE_DIR" "$RUN_DIR/jobs/$SLURM_JOB_ID"
JOB_DIR=$RUN_DIR/jobs/$SLURM_JOB_ID
printf '%s\n' "$SLURM_JOB_ID" > "$JOB_DIR/job-id"
SERVICE_PID=
cleanup() {
  if [[ -n "$SERVICE_PID" ]]; then
    kill -- "-$SERVICE_PID" 2>/dev/null || true
    wait "$SERVICE_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 143' TERM INT
setsid bash "$RUNTIME/lumi_serve_qwen38_reviewer.sbatch" >"$JOB_DIR/service.log" 2>&1 &
SERVICE_PID=$!
for ((i=0;i<360;i++)); do
  kill -0 "$SERVICE_PID" || { tail -n 60 "$JOB_DIR/service.log"; exit 1; }
  READY=0
  for ((r=0;r<4;r++)); do
    [[ -f "$SERVICE_DIR/service-$SLURM_JOB_ID-$r.ready" ]] && READY=$((READY+1))
  done
  [[ "$READY" == 4 ]] && break
  sleep 10
done
[[ "$READY" == 4 ]]
unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
CACHE=$BENCH/.cache/euroeval-reasoning
mkdir -p "$CACHE/uv" "$CACHE/xdg" "$BENCH/tmp/euroeval-$SLURM_JOB_ID"
ENV=(--env "PYTHONPATH=$RUNTIME/dfm-sdg" --env PYTHONNOUSERSITE=1 --env PYTHONDONTWRITEBYTECODE=1 --env HF_HOME=/scratch/project_465002751/.cache/huggingface --env "UV_CACHE_DIR=$CACHE/uv" --env "XDG_CACHE_HOME=$CACHE/xdg" --env "TMPDIR=$BENCH/tmp/euroeval-$SLURM_JOB_ID" --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=2)
for ((r=0;r<4;r++)); do
  ENV+=(--env "SDG_ENDPOINT__EUROEVAL${r}__BASE_URL=http://127.0.0.1:$((8137+r))/v1")
done
singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 "${ENV[@]}" "$SIF" \
  "$BENCH/bin/uv" run --offline --no-project --python /opt/venv/bin/python \
  -m sdg.packs.euroeval_reasoning.build generate "$RUN_DIR" >"$JOB_DIR/generation.log" 2>&1 &
CLIENT_PID=$!
# Fail promptly if the service dies while requests are in flight.
while kill -0 "$CLIENT_PID" 2>/dev/null; do
  if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
    kill "$CLIENT_PID" 2>/dev/null || true
    wait "$CLIENT_PID" || true
    exit 1
  fi
  sleep 10
done
wait "$CLIENT_PID"
printf 'Pilot complete: %s/outputs/REPORT.md\n' "$RUN_DIR"
