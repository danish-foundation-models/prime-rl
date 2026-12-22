#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem=56G
#SBATCH --time=00:20:00
#SBATCH --job-name=apertus-sft-head-bench
#SBATCH --output=/scratch/project_465002751/rasmus/artifacts/logs/apertus-sft-head-%j.log
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
exec srun --ntasks=1 "$ROOT/prime-rl/scripts/lumi_run_in_container.sh" python tools/benchmark_sft_lm_head.py \
  --output "$ROOT/artifacts/reports/apertus-sft-head-${SLURM_JOB_ID}.json"
