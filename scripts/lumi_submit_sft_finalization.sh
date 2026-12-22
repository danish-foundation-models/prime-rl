#!/usr/bin/env bash
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
DEPENDENCIES=${1:?Usage: lumi_submit_sft_finalization.sh jobid:jobid... [--dry-run]}
[[ "$DEPENDENCIES" =~ ^[0-9]+(:[0-9]+)*$ ]] || { echo 'Invalid dependency job IDs' >&2; exit 2; }
[[ $# == 1 || ( $# == 2 && "$2" == --dry-run ) ]] || exit 2
# Successful jobs can expire from slurmctld before long source builds finish.
# Verify them in accounting and depend only on jobs still active.
job_csv=${DEPENDENCIES//:/,}
job_states=$(sacct -nP -X -j "$job_csv" --format=JobID,State,ExitCode)
declare -A states exits
while IFS='|' read -r job_id state exit_code; do
 [[ -n "$job_id" ]] || continue
 states[$job_id]=$state
 exits[$job_id]=$exit_code
done <<< "$job_states"
active=()
IFS=':' read -r -a job_ids <<< "$DEPENDENCIES"
for job_id in "${job_ids[@]}"; do
 case "${states[$job_id]:-UNKNOWN}" in
  COMPLETED) [[ "${exits[$job_id]}" == '0:0' ]] || exit 1 ;;
  RUNNING|PENDING|COMPLETING|CONFIGURING) active+=("$job_id") ;;
  *) echo "Prerequisite $job_id is not successful or active: ${states[$job_id]:-UNKNOWN}" >&2; exit 1 ;;
 esac
done
dependency_args=()
if (( ${#active[@]} )); then
 active_dependencies=$(IFS=:; printf '%s' "${active[*]}")
 dependency_args=("--dependency=afterok:$active_dependencies" --kill-on-invalid-dep=yes)
fi
export SFT_BUILD_RECIPE_SHA256=$(sha256sum "$ROOT/post/configs/data_recipe_apertus_8b_2509_qwen35_agentic_apertus_tokens_sft_v5.yaml" | cut -d ' ' -f1)
export EUROEVAL_DECONTAMINATION_SHA256=$(sha256sum "$ROOT/artifacts/decontamination/euroeval-da-frozen-v1.json" | cut -d ' ' -f1)
args=(--account=project_465002751 --partition=small-g --nodes=1 --ntasks=1
 --gpus-per-node=1 --cpus-per-task=7 --mem=56G "--time=${SFT_FINALIZE_TIME:-48:00:00}"
 "${dependency_args[@]}" --job-name=sft-v5-render-pack
 "--output=$ROOT/artifacts/logs/source-reconstruction/finalize-%j.log"
 "$ROOT/prime-rl/scripts/lumi_finalize_sft_dataset.sbatch")
if [[ "${2:-}" == --dry-run ]]; then
 printf 'sbatch'; printf ' %q' "${args[@]}"; printf '\n'
else
 sbatch "${args[@]}"
fi
