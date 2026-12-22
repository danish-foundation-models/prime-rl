#!/usr/bin/env bash
#SBATCH --account=project_465002751
#SBATCH --partition=standard-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=apertus-sft-handoff
set -euo pipefail
B=/scratch/project_465002751/rasmus
ROOT=$1
export UV_CACHE_DIR=$B/.cache/uv
export SINGULARITY_BINDPATH=/pfs/lustrep4/scratch/project_465002751:/pfs/lustrep4/scratch/project_465002751,/pfs/lustrep4/scratch/project_465002751:/scratch/project_465002751
exec "$B/bin/uv" run --offline --no-project --python /usr/bin/python3.11 python "$ROOT/launch_apertus_distilled_sft.py" "$ROOT" "${@:2}"
