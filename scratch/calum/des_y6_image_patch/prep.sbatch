#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-prep
#SBATCH --time=03:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch prep.sbatch TILE [BANDS]
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source /project/6001537/cmurray/des_y6_redo/image_patch/.venv/bin/activate
cd /project/6001537/cmurray/des_y6_redo/image_patch
python -P prep_tile_cp.py $1 --bands ${2:-r,i,z}
