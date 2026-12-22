#!/usr/bin/env bash
# Wait for the owned first campaign task, then probe its full-context endpoints.
set -euo pipefail
BENCH=/scratch/project_465002751/rasmus
ROOT=$BENCH/artifacts/datasets/candidates/dfm10-quality-v1-20260907
OUT=$ROOT/qwen38-layout-check
JOB=21820204_0
mkdir -p "$OUT"
exec 9>"$OUT/monitor.lock"
flock -n 9 || { echo 'Another layout monitor holds the lock' >&2; exit 1; }
sha256sum --quiet -c "$OUT/pinned-monitor-files.sha256"
if [[ ${1:-} == --dry-run ]]; then
  printf 'Owned task=%s; wait for RUNNING, overlap2CPUs, endpoints8037..8040, no extra allocation\nFour full real candidates; xhigh/32K output/262K context\nSuccess requires four valid durable judgments and exact untruncated prompt-token counts\nMarker=%s/LAYOUT_COMPLETE.json\nNo queue release or quality/training admission\n' "$JOB" "$OUT"
  exit 0
fi
[[ ! -e "$OUT/LAYOUT_COMPLETE.json" ]]
printf '%s\n' "$$" >"$OUT/monitor.pid"
hostname >"$OUT/monitor.host"
exec > >(tee -a "$OUT/monitor.log") 2>&1
trap 'status=$?; if (( status != 0 )); then printf "Layout monitor exited with status=%s at %s\n" "$status" "$(date -u +%FT%TZ)" >"$OUT/LAYOUT_FAILED.txt"; fi' EXIT
printf 'LAYOUT_MONITOR_STARTED host=%s pid=%s utc=%s job=%s\n' "$(hostname)" "$$" "$(date -u +%FT%TZ)" "$JOB"
for ((i=0;i<12960;i++)); do
  STATE=$(squeue -h -j "$JOB" -o '%T' | head -n 1)
  if [[ "$STATE" == RUNNING ]]; then break; fi
  if [[ -z "$STATE" || "$STATE" == FAILED || "$STATE" == CANCELLED || "$STATE" == TIMEOUT ]]; then
    printf 'Owned task is no longer pending/running: %s\n' "$STATE"; exit 1
  fi
  if (( i % 30 == 0 )); then printf 'WAITING job=%s state=%s utc=%s\n' "$JOB" "$STATE" "$(date -u +%FT%TZ)"; fi
  sleep 20
done
[[ "$STATE" == RUNNING ]]
srun --jobid="$JOB" --overlap --nodes=1 --ntasks=1 --cpus-per-task=2 --gres=none bash "$OUT/run-on-node.sh"
