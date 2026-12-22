#!/usr/bin/env bash
#SBATCH --job-name=dfm10-full-review
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --hint=nomultithread
set -euo pipefail
# Bash 4.4 on LUMI has no `wait -n -p`.
supervise_review_children() {
  local slot pid remaining child_status
  local finished=()
  FAILED_CLIENT=-1
  FAILURE_REASON=none
  while true; do
    remaining=0
    for slot in "${!CLIENT_PIDS[@]}"; do
      [[ ${finished[slot]:-0} == 0 ]] || continue
      pid=${CLIENT_PIDS[slot]}
      if kill -0 "$pid" 2>/dev/null; then
        remaining=$((remaining+1))
        continue
      fi
      child_status=0
      wait "$pid" || child_status=$?
      finished[slot]=1
      if (( child_status != 0 )); then
        FAILED_CLIENT=$slot
        FAILURE_REASON=client_failed
        return "$child_status"
      fi
    done
    (( remaining > 0 )) || return 0
    if ! kill -0 "$SERVICE_PID" 2>/dev/null; then
      child_status=0
      wait "$SERVICE_PID" || child_status=$?
      FAILURE_REASON=service_exited
      (( child_status != 0 )) || child_status=1
      return "$child_status"
    fi
    sleep "${REVIEW_SUPERVISION_INTERVAL:-2}"
  done
}
BENCH=/scratch/project_465002751/rasmus
ROOT=${REVIEW_ROOT:-$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907}
SIF=/scratch/project_465002751/shared/sif/lumi-posttrain-u24r71-t211-vllm024.sif
: "${MODEL:?Provide pinned model snapshot}"
: "${SERVED_MODEL_NAME:?Provide the native service model name}"
: "${JUDGE_ID:?Provide independent judge ID}"
: "${REVIEW_RUNTIME:?Provide frozen review runtime}"
: "${REVIEW_CALIBRATION:?Provide frozen calibration file}"
: "${REVIEW_PERMIT:?Provide immutable signal-collection permit}"
: "${REVIEW_OUTPUT_ROOT:?Provide immutable campaign output directory}"
: "${REVIEW_SHARDS:?Provide total independent reviewer partitions for this judge}"
: "${SERVICE_LAUNCHER:?Provide frozen native service launcher}"
: "${CAMPAIGN_LAUNCHER:?Provide this frozen campaign launcher for continuation}"
export REPLICAS=${REPLICAS:-2}
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-131072}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
export MAX_TOKENS=${MAX_TOKENS:-32768}
export REVIEW_INPUT_DIR=${REVIEW_INPUT_DIR:-$ROOT/screened}
export PORT=${PORT:-8037}
export REVIEW_CYCLE=${REVIEW_CYCLE:-0}
export REVIEW_MAX_CYCLES=${REVIEW_MAX_CYCLES:-16}
export REVIEW_CLEANUP_GRACE_SECONDS=${REVIEW_CLEANUP_GRACE_SECONDS:-10}
REVIEW_NODE_INDEX=${SLURM_ARRAY_TASK_ID:-0}
OFFSET=$(( REVIEW_NODE_INDEX * REPLICAS ))
(( OFFSET + REPLICAS <= REVIEW_SHARDS ))
export SERVICE_DIR=$REVIEW_OUTPUT_ROOT/services/node-$REVIEW_NODE_INDEX
REVIEW_ENTRYPOINT=("$REVIEW_RUNTIME/review_dfm10_candidates.py")
if [[ -n ${REVIEW_SQLITE_BOOTSTRAP:-} ]]; then
  : "${REVIEW_SQLITE_BOOTSTRAP_SHA256:?Pin the operational SQLite bootstrap hash}"
  [[ "$(sha256sum "$REVIEW_SQLITE_BOOTSTRAP" | cut -d ' ' -f 1)" == "$REVIEW_SQLITE_BOOTSTRAP_SHA256" ]]
  : "${REVIEWER_SHA256:?Pin the unchanged frozen reviewer hash}"
  REVIEW_ENTRYPOINT=("$REVIEW_SQLITE_BOOTSTRAP" --reviewer "$REVIEW_RUNTIME/review_dfm10_candidates.py" --reviewer-sha256 "$REVIEWER_SHA256" --)
fi
if [[ -n ${CAMPAIGN_PIN_MANIFEST:-} ]]; then sha256sum --quiet -c "$CAMPAIGN_PIN_MANIFEST"; fi
if [[ ${1:-} == --dry-run ]]; then
  printf 'Judge: %s\nFrozen reviewer: %s\nCalibration: %s\nSignal-collection permit: %s\nPartitions: %s..%s of %s\nOutput: %s\nContinuation cycle: %s of %s\n' "$JUDGE_ID" "$REVIEW_RUNTIME" "$REVIEW_CALIBRATION" "$REVIEW_PERMIT" "$OFFSET" "$((OFFSET+REPLICAS-1))" "$REVIEW_SHARDS" "$REVIEW_OUTPUT_ROOT" "$REVIEW_CYCLE" "$REVIEW_MAX_CYCLES"
  bash "$SERVICE_LAUNCHER" --dry-run
  printf 'Supervisor: all client exits checked every 2s; bounded process-group cleanup; exact Slurm array-task deadline; fixed partitions resume from original SQLite ledgers\n'
  exit 0
fi
[[ -f "$REVIEW_PERMIT" && -f "$CAMPAIGN_LAUNCHER" ]]
JOB_SELECTOR=$SLURM_JOB_ID
if [[ -n ${SLURM_ARRAY_JOB_ID:-} && -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
  JOB_SELECTOR=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
fi
JOB_RECORD=$(scontrol show job "$JOB_SELECTOR" --oneliner)
[[ "$JOB_RECORD" != *$'\n'* ]] || { printf 'Expected one Slurm task record for %s\n' "$JOB_SELECTOR" >&2; exit 1; }
END_TIME=$(sed -n 's/.* EndTime=\([^ ]*\).*/\1/p' <<< "$JOB_RECORD")
[[ -n "$END_TIME" && "$END_TIME" != Unknown ]]
ALLOCATION_DEADLINE=$(date -d "$END_TIME" +%s)
DEPENDENCY_JOB=$JOB_SELECTOR
mkdir -p "$SERVICE_DIR"
CACHE=$BENCH/.cache/dfm10-quality-review
mkdir -p "$CACHE/tmp" "$CACHE/uv"
CLIENT_PIDS=()
CLIENT_OUTPUTS=()
CLIENT_LOGS=()
cleanup() {
  trap - EXIT TERM INT
  local pid deadline alive
  local groups=("${CLIENT_PIDS[@]}")
  if [[ -n ${SERVICE_PID:-} ]]; then groups+=("$SERVICE_PID"); fi
  for pid in "${groups[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  deadline=$((SECONDS+REVIEW_CLEANUP_GRACE_SECONDS))
  while (( SECONDS < deadline )); do
    alive=0
    for pid in "${groups[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then alive=1; break; fi
    done
    (( alive )) || break
    sleep 1
  done
  for pid in "${groups[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
setsid bash "$SERVICE_LAUNCHER" &
SERVICE_PID=$!
# Wait for every endpoint before starting any review client.
for ((slot=0;slot<REPLICAS;slot++)); do
  SERVER_PORT=$((PORT+slot))
  until curl -fsS --connect-timeout 5 --max-time 10 "http://127.0.0.1:$SERVER_PORT/v1/models" >/dev/null 2>&1; do
    kill -0 "$SERVICE_PID" || { printf 'Service exited before readiness\n' >&2; exit 1; }
    sleep 10
  done
done
for ((slot=0;slot<REPLICAS;slot++)); do
  IDX=$((OFFSET+slot));SERVER_PORT=$((PORT+slot))
  printf -v REPLICA_NAME 'replica-%03d' "$IDX"
  OUT=$REVIEW_OUTPUT_ROOT/$REPLICA_NAME
  mkdir -p "$OUT"
  GENERATION_ARGS=()
  if [[ -n ${REVIEW_GENERATION_CONFIG:-} ]]; then GENERATION_ARGS=(--generation-config "$REVIEW_GENERATION_CONFIG"); fi
  setsid singularity exec --cleanenv -B /scratch/project_465002751:/scratch/project_465002751 -B /scratch/project_465002183:/scratch/project_465002183:ro \
    --env HF_HOME=/scratch/project_465002751/.cache/huggingface --env TOKENIZERS_PARALLELISM=false --env OMP_NUM_THREADS=2 \
    --env PYTHONPATH="$REVIEW_RUNTIME" --env TMPDIR="$CACHE/tmp" --env UV_CACHE_DIR="$CACHE/uv" \
    "$SIF" "$BENCH/bin/uv" run --offline --no-project --python /opt/venv/bin/python python "${REVIEW_ENTRYPOINT[@]}" \
    --root "$ROOT" --output "$OUT" --url "http://127.0.0.1:$SERVER_PORT/v1" --model "$SERVED_MODEL_NAME" --tokenizer "$MODEL" \
    --calibration "$REVIEW_CALIBRATION" --concurrency "$MAX_NUM_SEQS" --max-model-len "$MAX_MODEL_LEN" --max-tokens "$MAX_TOKENS" \
    --input-dir "$REVIEW_INPUT_DIR" "${GENERATION_ARGS[@]}" \
    --judge-id "$JUDGE_ID" --review-permit "$REVIEW_PERMIT" --structured-output \
    --allocation-deadline-unix "$ALLOCATION_DEADLINE" --stop-after-seconds 165600 --shard-index "$IDX" --shard-count "$REVIEW_SHARDS" --watch >"$OUT/client-${SLURM_JOB_ID}.log" 2>&1 &
  CLIENT_PIDS+=("$!");CLIENT_OUTPUTS+=("$OUT/progress.json");CLIENT_LOGS+=("$OUT/client-${SLURM_JOB_ID}.log")
done
STATUS=0
supervise_review_children || STATUS=$?
if (( STATUS != 0 && FAILED_CLIENT >= 0 )); then
  if rg -q 'sqlite3\.OperationalError: (unable to open database file|database is locked)|No space left on device|Disk quota exceeded' "${CLIENT_LOGS[FAILED_CLIENT]}"; then
    FAILURE_REASON=client_filesystem_failure
    STATUS=75
  fi
fi
if (( STATUS == 0 )); then
  for progress in "${CLIENT_OUTPUTS[@]}"; do
    if ! rg -q '"(bulk_complete|paused_for_allocation_end)": true' "$progress"; then
      STATUS=65
      FAILURE_REASON=client_missing_completion_receipt
      break
    fi
  done
fi
STATUS_FILE=$SERVICE_DIR/supervision-${SLURM_JOB_ID}.json
if ! { printf '{"job":"%s","node_index":%s,"exit_status":%s,"reason":"%s","failed_client_slot":%s,"updated_unix":%s,"training_admitted":false}\n' \
    "$JOB_SELECTOR" "$REVIEW_NODE_INDEX" "$STATUS" "$FAILURE_REASON" "$FAILED_CLIENT" "$(date +%s)" >"$STATUS_FILE.tmp" && mv "$STATUS_FILE.tmp" "$STATUS_FILE"; }; then
  printf 'Could not persist supervisor status: job=%s status=%s reason=%s failed_client=%s\n' "$JOB_SELECTOR" "$STATUS" "$FAILURE_REASON" "$FAILED_CLIENT" >&2
fi
printf '%s\n' "$STATUS" >"$SERVICE_DIR/clients-${SLURM_JOB_ID}.exit" || true
if (( STATUS != 0 )); then
  printf 'Review allocation stopping: job=%s status=%s reason=%s failed_client=%s\n' "$JOB_SELECTOR" "$STATUS" "$FAILURE_REASON" "$FAILED_CLIENT" >&2
  exit "$STATUS"
fi
# A normal pause is resumable; calibration or inference failures require inspection.
NEEDS_CONTINUATION=0
for progress in "${CLIENT_OUTPUTS[@]}"; do
  if rg -q '"paused_for_allocation_end": true' "$progress"; then NEEDS_CONTINUATION=1; fi
done
if (( NEEDS_CONTINUATION )); then
  NEXT=$((REVIEW_CYCLE+1))
  if (( NEXT >= REVIEW_MAX_CYCLES )); then
    printf 'Continuation limit reached; resumable work remains\n' >"$SERVICE_DIR/NEEDS_ATTENTION-${SLURM_JOB_ID}"
    exit 2
  fi
  CONTINUATION_ARGS=()
  if [[ -n ${REVIEW_CAMPAIGN_TAG:-} ]]; then CONTINUATION_ARGS=(--comment="$REVIEW_CAMPAIGN_TAG"); fi
  sbatch --parsable "${CONTINUATION_ARGS[@]}" --dependency="afterok:$DEPENDENCY_JOB" --array="$REVIEW_NODE_INDEX" \
    --export="ALL,REVIEW_CYCLE=$NEXT" --output="$REVIEW_OUTPUT_ROOT/slurm-%A_%a.out" \
    --error="$REVIEW_OUTPUT_ROOT/slurm-%A_%a.err" "$CAMPAIGN_LAUNCHER" >"$SERVICE_DIR/continuation-${SLURM_JOB_ID}.jobid"
fi
