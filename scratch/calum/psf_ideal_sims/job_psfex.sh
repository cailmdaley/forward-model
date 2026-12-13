#!/bin/bash
#SBATCH --job-name=psfideal-psfex
#SBATCH --output=/scratch/cmurray/psfideal/logs/%x-%j.out
# PSFEx itself on a stamp run:  ~/bin/sbatch-fair -c 8 --mem=16G -t 1:00:00 job_psfex.sh SIMDIR WORKDIR OUT.npz
module load StdEnv/2023 gcc python/3.12 apptainer
source ~/venvs/piff/bin/activate
export OMP_NUM_THREADS=1
cd /project/6001537/cmurray/psf_ideal_sims
SIF=/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif
CFG=/home/cmurray/code/shapepipe-colour/workflow/config/cfis/default_0p7.psfex
python -P psfex_fit.py prep "$1" "$2"
cd "$2"
# one PSFEx per CCD, SLURM_CPUS_PER_TASK at a time
ls e*_c*.cat | xargs -P ${SLURM_CPUS_PER_TASK:-1} -I{} sh -c "apptainer exec --bind /project,/scratch,/home $SIF psfex {} -c $CFG -PSF_DIR . -WRITE_XML N -CHECKPLOT_DEV NULL -CHECKPLOT_TYPE NONE -CHECKIMAGE_TYPE NONE -OUTCAT_TYPE NONE > /dev/null 2>&1 || echo 'psfex failed on {}'"
ls *.psf | wc -l
cd /project/6001537/cmurray/psf_ideal_sims
python -P psfex_fit.py score "$1" "$2" "$3"
