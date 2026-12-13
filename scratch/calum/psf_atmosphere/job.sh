#!/bin/bash
#SBATCH --job-name=psfatm
#SBATCH --output=/scratch/cmurray/psfatm/logs/%x-%j.out
# usage: ~/bin/sbatch-fair -c N --mem=.. -t .. job.sh SCRIPT ARGS...
module load StdEnv/2023 gcc python/3.12
virtualenv --no-download $SLURM_TMPDIR/env && source $SLURM_TMPDIR/env/bin/activate
pip install --no-index --quiet numpy scipy astropy matplotlib h5py
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /project/6001537/cmurray/psf_atmosphere
python -P "$@"
