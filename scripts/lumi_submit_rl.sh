#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

LUMI_ROOT=${LUMI_ROOT:-/scratch/project_465002751/rasmus}
set -a
for ENV_FILE in "$LUMI_ROOT/post/.env" "$LUMI_ROOT/prime-rl/.env" "$REPO_DIR/.env"; do
  if [[ -f "$ENV_FILE" ]]; then
    source "$ENV_FILE"
  fi
done
set +a

LUMI_ROOT=${LUMI_ROOT:-/scratch/project_465002751/rasmus}
SIF=${SIF:-/scratch/project_465002751/shared/sif/lumi-posttrain-u24r72-t213-vllm028.sif}
HF_HOME=${PRIME_RL_HF_HOME:-/scratch/project_465002751/.cache/huggingface}
UV_CACHE_DIR=${PRIME_RL_UV_CACHE_DIR:-$LUMI_ROOT/.cache/uv}
XDG_CACHE_HOME=${PRIME_RL_XDG_CACHE_HOME:-$LUMI_ROOT/.cache}
WANDB_CACHE_DIR=${PRIME_RL_WANDB_CACHE_DIR:-$LUMI_ROOT/.cache/wandb}
WANDB_CONFIG_DIR=${PRIME_RL_WANDB_CONFIG_DIR:-$LUMI_ROOT/.cache/wandb-config}
MPLCONFIGDIR=${PRIME_RL_MPLCONFIGDIR:-$LUMI_ROOT/.cache/matplotlib}
TMPDIR=${PRIME_RL_TMPDIR:-$LUMI_ROOT/tmp/submit}
CONFIG=${CONFIG:-$REPO_DIR/configs/lumi/rl_single_node.toml}

mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$XDG_CACHE_HOME" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$MPLCONFIGDIR" "$TMPDIR"

export LUMI_ROOT SIF HF_HOME UV_CACHE_DIR XDG_CACHE_HOME WANDB_CACHE_DIR WANDB_CONFIG_DIR MPLCONFIGDIR TMPDIR

CONFIG=$(readlink -f "$CONFIG")
[[ -f "$CONFIG" ]] || {
  echo "FATAL: config not found: $CONFIG" >&2
  exit 1
}
CONTAINER_CONFIG=$CONFIG
if [[ "$CONFIG" == "$REPO_DIR/"* ]]; then
  CONTAINER_CONFIG=/workdir/${CONFIG#"$REPO_DIR/"}
else
  HOST_LUMI_ROOT=$(readlink -f "$LUMI_ROOT")
  if [[ "$CONFIG" == "$HOST_LUMI_ROOT/"* ]]; then
    CONTAINER_CONFIG=$LUMI_ROOT/${CONFIG#"$HOST_LUMI_ROOT/"}
  fi
fi

USER_DRY_RUN=false
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" || "$arg" == "--dry-run=true" ]]; then
    USER_DRY_RUN=true
  fi
done

RENDER_ARGS=("$@")
if [[ "$USER_DRY_RUN" == false ]]; then
  RENDER_ARGS+=(--dry-run)
fi

export PRIME_RL_METADATA_DIR=$("$SCRIPT_DIR/lumi_prepare_runtime.sh")
[[ -f "$PRIME_RL_METADATA_DIR/.ready" ]]

"$SCRIPT_DIR/lumi_run_in_container.sh" \
  python /workdir/scripts/lumi_refresh_offline_manifests.py \
  --config "$CONTAINER_CONFIG" --check

render_log=$(mktemp "$TMPDIR/prime-rl-render.XXXXXX")
trap 'rm -f "$render_log"' EXIT
"$SCRIPT_DIR/lumi_run_in_container.sh" \
  rl @ "$CONTAINER_CONFIG" \
  --slurm.project-dir "$REPO_DIR" \
  "${RENDER_ARGS[@]}" 2>&1 | tee "$render_log"

SBATCH_PATH=$(sed -E 's/\x1B\[[0-9;]*[mK]//g' "$render_log" \
  | sed -nE 's/^[[:space:]]*sbatch ([^[:space:]]+).*$/\1/p' \
  | tail -n 1)
[[ -n "$SBATCH_PATH" && -f "$SBATCH_PATH" ]] || {
  echo "FATAL: could not find rendered RL sbatch path in launcher output" >&2
  exit 1
}
# Check the actual rendered backend, including any CLI overrides, during dry-runs too.
if grep -q 'epp --pool-name' "$SBATCH_PATH"; then
  ROUTER_CHECK_ARGS=()
  if grep -q '^[[:space:]]*pd-sidecar ' "$SBATCH_PATH"; then ROUTER_CHECK_ARGS+=(--pd); fi
  "$SCRIPT_DIR/lumi_run_in_container.sh" bash /workdir/scripts/lumi_check_router.sh "${ROUTER_CHECK_ARGS[@]}"
fi
RESOLVED_CONFIG_DIR=$(sed -n 's/^export CONFIG_DIR=//p' "$SBATCH_PATH")
[[ -d "$RESOLVED_CONFIG_DIR" ]] || { echo "FATAL: resolved config directory missing" >&2; exit 1; }
# The saved source TOML predates CLI overrides. Use the actual replica count
# from the launcher when it is present (multi-node inference).
RESOLVED_REPLICAS=$(sed -n 's/^export NUM_INFER_REPLICAS=//p' "$SBATCH_PATH")
"$LUMI_ROOT/bin/uv" run --offline --no-project --python /usr/bin/python3.11 \
  python "$SCRIPT_DIR/lumi_check_inference_slots.py" "$RESOLVED_CONFIG_DIR" "$RESOLVED_REPLICAS"
if [[ "$USER_DRY_RUN" == true ]]; then
  exit 0
fi

"$LUMI_ROOT/bin/uv" run --offline --no-project --python /usr/bin/python3.11 \
  python "$SCRIPT_DIR/lumi_check_rl_credentials.py" "$RESOLVED_CONFIG_DIR"
SBATCH_BIN=${SBATCH_BIN:-sbatch}
command -v "$SBATCH_BIN" >/dev/null || {
  echo "FATAL: host sbatch command not found: $SBATCH_BIN" >&2
  exit 1
}
"$SBATCH_BIN" "$SBATCH_PATH"
