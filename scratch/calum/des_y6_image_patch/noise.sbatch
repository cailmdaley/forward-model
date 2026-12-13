#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-noise
#SBATCH --time=1:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch noise.sbatch TILE   -> data/TILE/qa/noise_vs_weight.json
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
python noise_vs_weight.py tile "$1" $SLURM_CPUS_PER_TASK
