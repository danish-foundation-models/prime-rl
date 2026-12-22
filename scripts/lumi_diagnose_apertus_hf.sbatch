#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=56
#SBATCH --mem=400G
#SBATCH --time=00:15:00
#SBATCH --job-name=apertus-hf-diagnosis
#SBATCH --output=/scratch/project_465002751/rasmus/artifacts/evaluations/apertus-diagnosis-20260907/hf-inference-%j.log
set -euo pipefail
ROOT=/scratch/project_465002751/rasmus
exec srun --ntasks=1 "$ROOT/prime-rl/scripts/lumi_run_in_container.sh" torchrun --standalone --nproc_per_node=4 tools/diagnose_apertus_hf_inference.py
