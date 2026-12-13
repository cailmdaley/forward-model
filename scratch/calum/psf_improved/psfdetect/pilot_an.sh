#!/bin/bash
#SBATCH --job-name=psfdetect-an
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
#   ~/bin/sbatch-fair -c 16 --mem=96G -t 2:00:00 pilot_an.sh
set -eo pipefail
module load apptainer/1.4.5
HERE=/project/6001537/cmurray/psf_improved/psfdetect
apptainer exec --cleanenv --env PYTHONPATH=$HERE/shapepipe/src --env OMP_NUM_THREADS=1 --bind /project --bind /scratch \
  /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif \
  python $HERE/pilot_an.py ${SLURM_CPUS_PER_TASK:-16} coadd_psf-0.6 coadd_psf-0.7 coadd_psf-0.8 gauss3_psf_e-1.0 gauss3_psf_e-1.1
