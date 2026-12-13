#!/bin/bash
#SBATCH --time=00:45:00 --cpus-per-task=1 --mem=24G --job-name=psfdetect-realalpha
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
# usage: real_alpha.sh TEST_KEY OUT.json LABEL   (round reference: stamp campaign 5f99f071450b)
module load apptainer/1.4.5
C=/scratch/cmurray/psf_improved/cache/campaign; J=/scratch/cmurray/psf_improved/psfdetect/photjoin
apptainer exec --cleanenv --env OMP_NUM_THREADS=1 --bind /project --bind /scratch /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif \
  python /project/6001537/cmurray/psf_improved/psfdetect/real_alpha.py $C/5f99f071450b/products $C/$1/products \
  $J/test_5f99f071450b.fits $J/photjoin_$1.fits "$2" "$3"
