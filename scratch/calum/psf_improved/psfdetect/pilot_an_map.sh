#!/bin/bash
#SBATCH --job-name=psfdetect-anmap
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
#   ~/bin/sbatch-fair -c 16 --mem=96G -t 2:00:00 pilot_an.sh
set -eo pipefail
module load apptainer/1.4.5
HERE=/project/6001537/cmurray/psf_improved/psfdetect
apptainer exec --cleanenv --env PYTHONPATH=$HERE/shapepipe/src --env OMP_NUM_THREADS=1 --env PILOT_JSON=$HERE/pilot_map.json --bind /project --bind /scratch \
  /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif \
  python $HERE/pilot_an.py ${SLURM_CPUS_PER_TASK:-16} map-3.5 map-4.0 map-4.5 coadd_psf-0.7
