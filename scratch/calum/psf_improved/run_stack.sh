#!/bin/bash
#SBATCH --job-name=psfstack
#SBATCH --output=/project/6001537/cmurray/psf_improved/logs/%x-%j.out
# The star stage's waterfall then its scoring, on all exposures of stars/.
#   ~/bin/sbatch-fair -c 8 --mem=48G -t 4:00:00 run_stack.sh
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} FLEXIBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
D=/project/6001537/cmurray/psf_improved; S=/scratch/cmurray/psf_improved
SO=${STACK_OUT:-$S/stack}; SC=${SCORE_OUT:-$D/out/stack_score.json}
python $D/stack.py "$S/stars/exp-*.npz" $SO || exit 1
python $D/score_stack.py "$SO/exp-*.npz" $SC 200
