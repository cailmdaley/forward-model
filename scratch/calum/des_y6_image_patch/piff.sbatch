#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-piff
#SBATCH --time=03:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=1
#SBATCH --array=0-7
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%A_%a.out
# usage: sbatch piff.sbatch TILE BAND [--qa-only]   (8 tasks split the CCD epochs; then merge_piff_info.py)
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source /project/6001537/cmurray/des_y6_redo/image_patch/.venv/bin/activate
cd /project/6001537/cmurray/des_y6_redo/image_patch
export OMP_NUM_THREADS=1
python -P run_piff_tile.py $1 $2 "${@:3}" --ntasks ${SLURM_ARRAY_TASK_COUNT} --task ${SLURM_ARRAY_TASK_ID}
