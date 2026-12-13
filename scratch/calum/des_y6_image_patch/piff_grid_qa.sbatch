#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-pgrid
#SBATCH --time=1:00:00
#SBATCH --mem-per-cpu=2G
#SBATCH --cpus-per-task=8
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch piff_grid_qa.sbatch TILE BANDS   (v15 Piff-failure test on every model; piff_grid_qa.py)
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
export OMP_NUM_THREADS=1
for b in $(echo $2 | grep -o .); do python piff_grid_qa.py $1 $b $SLURM_CPUS_PER_TASK; done
