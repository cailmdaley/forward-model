#!/bin/bash
#SBATCH --job-name=psfatm-gp2
#SBATCH --output=/scratch/cmurray/psfatm/logs/%x-%A_%a.out
# usage: ~/bin/sbatch-fair --array=0-15 -c 2 --mem=8G -t 2:00:00 gp_job.sh NTASK [ml|survey]
module load StdEnv/2023 gcc python/3.12
virtualenv --no-download $SLURM_TMPDIR/env && source $SLURM_TMPDIR/env/bin/activate
pip install --no-index --quiet numpy scipy
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /project/6001537/cmurray/psf_atmosphere
python -P ${3:-gp.py} $1 $SLURM_ARRAY_TASK_ID ${2:-ml}
