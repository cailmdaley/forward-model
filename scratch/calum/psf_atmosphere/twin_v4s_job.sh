#!/bin/bash
#SBATCH --job-name=psfatm-twinv4s
#SBATCH --output=/scratch/cmurray/psfatm/logs/%x-%A_%a.out
# usage: ~/bin/sbatch-fair --array=0-5 -c 2 --mem=8G -t 1:00:00 twin_v4s_job.sh NTASK   (BF=1 in the env keeps brighter-fatter)
module load StdEnv/2023 gcc python/3.12
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /project/6001537/cmurray/psf_atmosphere
python -P twin_v4s.py $1 $SLURM_ARRAY_TASK_ID
