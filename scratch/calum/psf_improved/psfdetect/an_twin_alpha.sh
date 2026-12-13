#!/bin/bash
#SBATCH --job-name=psfdetect-alpha
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
#   ~/bin/sbatch-fair -c 2 --mem=32G -t 1:00:00 an_twin_alpha.sh REF TEST OUT.json [LABELS]
module load apptainer/1.4.5
apptainer exec --cleanenv --env OMP_NUM_THREADS=1 --bind /project --bind /scratch \
  /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif python /project/6001537/cmurray/psf_improved/psfdetect/an_twin_alpha.py "$@"
