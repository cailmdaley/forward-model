#!/bin/bash
#SBATCH --job-name=sampleA
#SBATCH --output=/scratch/cmurray/psf_improved/logs/%x-%j.log
# usage: ~/bin/sbatch-fair -c 1 --mem=.. -t .. job.sh SCRIPT ARGS...   (Piff venv: astropy, scipy, numpy, galsim)
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1
cd /project/6001537/cmurray/psf_improved/sampleA
python "$@"
