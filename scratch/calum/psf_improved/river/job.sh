#!/bin/bash
#SBATCH --job-name=river
#SBATCH --output=/project/6001537/cmurray/psf_improved/logs/%x-%j.out
# usage: ~/bin/sbatch-fair -c 8 --mem=32G -t 1:00:00 job.sh deliver.py REGION REF BRANCH...
source /project/6001537/cmurray/unions_shear_systematics/psffix/env.sh
export NT=${SLURM_CPUS_PER_TASK:-1} OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
cd /project/6001537/cmurray/psf_improved/river
python "$@"
