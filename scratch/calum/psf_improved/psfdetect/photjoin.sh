#!/bin/bash
#SBATCH --time=00:30:00 --cpus-per-task=1 --mem=8G --job-name=psfdetect-photjoin
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
# usage: photjoin.sh OUT.fits SRC [SRC ...]
module load apptainer/1.4.5
apptainer exec --cleanenv --bind /project --bind /scratch /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif \
  python /project/6001537/cmurray/psf_improved/psfdetect/photjoin.py /scratch/cmurray/psf_improved/inputs/catalogues "$@"
