#!/bin/bash
#SBATCH --job-name=psfideal
#SBATCH --output=/scratch/cmurray/psfideal/logs/%x-%j.out
# usage: ~/bin/sbatch-fair -c N --mem=.. -t .. job.sh SCRIPT ARGS...   (env vars pass through)
module load StdEnv/2023 gcc python/3.12
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=1
cd /project/6001537/cmurray/psf_ideal_sims
python -P "$@"
