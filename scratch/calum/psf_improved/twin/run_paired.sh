#!/bin/bash
#SBATCH --job-name=twin-paired
#SBATCH --output=/project/6001537/cmurray/psf_improved/logs/%x-%j.out
# usage: ~/bin/sbatch-fair -c 1 --mem=8G -t 0:20:00 run_paired.sh paired_m.py ARGS...
module load apptainer 2>/dev/null
cd /project/6001537/cmurray/psf_improved/twin
apptainer exec --cleanenv --bind /project --bind /scratch /scratch/cmurray/psf_improved/containers/sp_validation-pr528.sif python "$@"
