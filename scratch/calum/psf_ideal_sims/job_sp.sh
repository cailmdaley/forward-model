#!/bin/bash
#SBATCH --job-name=psfideal-sp
#SBATCH --output=/scratch/cmurray/psfideal/logs/%x-%j.out
# ShapePipe container (ngmix) with the clone on PYTHONPATH.  ~/bin/sbatch-fair -c N --mem=.. -t .. job_sp.sh SCRIPT ARGS
module load apptainer
SIF=/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif
CL=/home/cmurray/code/shapepipe-colour
cd /project/6001537/cmurray/psf_ideal_sims
apptainer exec --bind /project,/scratch,/home $SIF env PYTHONPATH=$CL/src OMP_NUM_THREADS=1 python "$@"
