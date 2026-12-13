#!/bin/bash
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --job-name=fppsf
#SBATCH --output=/scratch/cmurray/fppsf/logs/%x-%j.out
# usage: ~/bin/sbatch-fair [--mem=..] job.sh SCRIPT ARGS...   (TreeCorr venv on node-local disk; project is near its file quota)
module load StdEnv/2023 gcc python/3.12
virtualenv --no-download $SLURM_TMPDIR/env && source $SLURM_TMPDIR/env/bin/activate
pip install --no-index --quiet numpy scipy astropy h5py treecorr matplotlib
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd /project/6001537/cmurray/megacam_fp_psf
python -P "$@"
