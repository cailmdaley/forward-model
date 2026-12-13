#!/bin/bash
#SBATCH --job-name=psfideal-arr
#SBATCH --output=/scratch/cmurray/psfideal/logs/%x-%A_%a.out
# One fit5 exposure per array task:  ~/bin/sbatch-fair -c 16 --mem=24G -t 03:00:00 --array=0-139%20 job_arr.sh OUTDIR
module load StdEnv/2023 gcc python/3.12
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=1
cd /project/6001537/cmurray/psf_ideal_sims
E=$(python -c "import inputs as I, os; print(os.path.basename(I.FIT5[$SLURM_ARRAY_TASK_ID])[4:-4])")
[ -s $1/sim-$E.npz ] && { echo "exists $E"; exit 0; }
python -P sim.py $1 $SLURM_CPUS_PER_TASK $SLURM_ARRAY_TASK_ID
