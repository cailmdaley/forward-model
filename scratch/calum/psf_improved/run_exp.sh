#!/bin/bash
#SBATCH --job-name=psfimp
#SBATCH --output=/project/6001537/cmurray/psf_improved/logs/%x-%A_%a.out
# One exposure per array task (line N of LIST): PSFEx refits of the base arms (container), then moments at the scored
# held-out stars (Piff venv). Selection (sel-E.npz) is the DES-chain thread's run 1, reused unchanged.
#   ~/bin/sbatch-fair --array=1-140 -c 4 --mem=8G -t 1:00:00 run_exp.sh
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
LIST=/project/6001537/cmurray/unions_shear_systematics/starsel/exp_all.txt
OUT=${OUT:-/scratch/cmurray/psf_improved/stars}
E=$(sed -n "${SLURM_ARRAY_TASK_ID}p" $LIST)
[ -s $OUT/exp-$E.npz ] && { echo "$E done"; exit 0; }
T=$SLURM_TMPDIR; tar -C $T -xf /scratch/cmurray/starsel/pkg/$E.tar
SEL=/scratch/cmurray/psflead/deschain/run1/sel/sel-$E.npz
NC=${SLURM_CPUS_PER_TASK:-1}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
module load StdEnv/2023 gcc python/3.12 apptainer
SIF=/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif
D=/project/6001537/cmurray/psf_improved
apptainer exec --bind $T,/project,/scratch $SIF python $D/refit.py $T/$E $SEL $T/psf $NC || exit 1
source ~/venvs/piff/bin/activate
python $D/score_exp.py $T/$E $SEL $T/psf $OUT/exp-$E.npz
