#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-fetch
#SBATCH --time=12:00:00
#SBATCH --mem=4G
#SBATCH --cpus-per-task=2
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch fetch_tile.sbatch DES0226-0416 [BANDS, default r,i,z]   (resumable: rerun to continue)
set -eo pipefail
T=$1
D=/project/6001537/cmurray/des_y6_redo/image_patch
cd $D
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source $D/.venv/bin/activate
python fetch_tile_cp.py $T $D/data/$T --bands ${2:-r,i,z}
du -sb $D/data/$T
