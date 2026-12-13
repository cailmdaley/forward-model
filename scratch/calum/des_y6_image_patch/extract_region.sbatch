#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-extract
#SBATCH --time=03:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch extract_region.sbatch {metadetect|metadetect_notomo|piff} RA0 RA1 DEC0 DEC1
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12 arrow/23.0.1
source ~/ia_pylibs/venv_des/bin/activate
D=/project/6001537/cmurray/des_y6_redo/image_patch
python -P $D/extract_region.py $1 $D/des_public/region $2 $3 $4 $5
