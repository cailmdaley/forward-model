#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-postpiff
#SBATCH --time=0:30:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch post_piff.sbatch TILE BAND
#   after piff.sbatch: merge the Piff results into the info yaml, then key each model's WCS on
#   its CCD number (rekey needs the merged piff_path, so the order matters), then Piff vs DES QA.
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
python merge_piff_info.py $1 $2
python rekey_piff_chipnum.py $1 $2
python piff_vs_des.py $1 $2
