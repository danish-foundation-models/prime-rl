#!/usr/bin/env bash
# Release a held campaign only after the first allocation proves the layout.
set -euo pipefail
ENV_FILE=${1:?campaign environment}
PROBE_COMPLETE=${2:?successful layout receipt}
source "$ENV_FILE"
exec 9>"$REVIEW_OUTPUT_ROOT/expansion.lock"
flock -n 9 || exit 0
[[ ! -f "$REVIEW_OUTPUT_ROOT/EXPANSION_COMPLETE" ]] || exit 0
FIRST=$(cat "$REVIEW_OUTPUT_ROOT/first-node.jobid")
HELD=$(cat "$REVIEW_OUTPUT_ROOT/remaining-nodes.jobid")
PERMIT_SHA=$(sha256sum "$REVIEW_PERMIT" | cut -d' ' -f1)
while true; do
  READY=1
  if [[ ! -f "$PROBE_COMPLETE" ]] || ! jq -e ' .success == true and .rows == 4 and .all_judgments_valid == true and .all_prompt_lengths_exact == true ' "$PROBE_COMPLETE" >/dev/null; then READY=0; fi
  for i in 0 1 2 3; do
    printf -v NAME 'replica-%03d' "$i"
    DIR=$REVIEW_OUTPUT_ROOT/$NAME
    if [[ ! -f "$DIR/collection-permit.json" || ! -f "$DIR/progress.json" ]]; then READY=0; continue; fi
    jq -e --arg sha "$PERMIT_SHA" '.sha256 == $sha and .training_admitted == false' "$DIR/collection-permit.json" >/dev/null || { printf 'Permit mismatch\n' >"$REVIEW_OUTPUT_ROOT/EXPANSION_NEEDS_ATTENTION"; exit 1; }
    jq -e '((.counts.accept // 0) + (.counts.reject // 0) + (.counts.uncertain // 0)) >= 1 and (.stopped_for_backend_failures != true)' "$DIR/progress.json" >/dev/null || READY=0
  done
  if (( READY )); then
    # sbatch was dry-run before the held array submission; release does not change it.
    scontrol release "$HELD"
    printf 'Released %s after successful full-row layout check and four calibrated bulk reviewers at %s\n' "$HELD" "$(date -Is)" >"$REVIEW_OUTPUT_ROOT/EXPANSION_COMPLETE"
    exit 0
  fi
  STATE=$(squeue -h -j "$FIRST" -o '%T' | head -1)
  if [[ -z "$STATE" || "$STATE" =~ ^(FAILED|CANCELLED|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY)$ ]]; then
    printf 'First allocation no longer active; remaining array %s stays held. Inspect %s.\n' "$HELD" "$FIRST" >"$REVIEW_OUTPUT_ROOT/EXPANSION_NEEDS_ATTENTION"
    exit 1
  fi
  sleep 30
done
