#!/usr/bin/env bash
#SBATCH --job-name=apertus-checkpoint-eval
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --exclusive=user
#SBATCH --hint=nomultithread
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
EXPORT_PRIME_ROOT=${SFT_EVAL_PRIME_ROOT:-$ROOT/prime-rl}
# These evaluations use one node. Do not inherit training rendezvous state
# or load external network plugins for local RCCL collectives.
unset MASTER_ADDR MASTER_PORT RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE
export NCCL_NET=Socket NCCL_NET_PLUGIN=none NCCL_SOCKET_IFNAME=lo
export NCCL_IB_DISABLE=1 NCCL_DEBUG=INFO
# The watcher resolves Lustre paths on the host; expose that same namespace
# for the converter and evaluator, including paths embedded in saved configs.
physical_project=$(readlink -f /scratch/project_465002751)
export SINGULARITY_BINDPATH="${SINGULARITY_BINDPATH:+$SINGULARITY_BINDPATH,}$physical_project:$physical_project,$physical_project:/scratch/project_465002751"
if [[ -n "${SFT_EVAL_CHECKPOINT:-}" ]]; then
  [[ -f "$SFT_EVAL_CHECKPOINT/trainer/.metadata" ]] || { echo 'Checkpoint is not committed'; exit 1; }
  [[ ! -e "$MODEL" ]] || { echo 'Refusing to overwrite HF export'; exit 1; }
  srun --ntasks=1 "$EXPORT_PRIME_ROOT/scripts/lumi_run_in_container.sh" \
    python tools/convert_dcp_to_bf16.py "$SFT_EVAL_CHECKPOINT" "$MODEL"
fi
exec bash "$ROOT/dfm-evals/lumi/run_suite.sbatch"
