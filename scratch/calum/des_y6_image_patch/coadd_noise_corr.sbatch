#!/bin/bash
#SBATCH --job-name=ip-cnc
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3G
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
set -eo pipefail
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
cd /project/6001537/cmurray/des_y6_redo/image_patch
source .venv/bin/activate
export OMP_NUM_THREADS=1
python coadd_noise_corr.py data/DES0226-0416/pizza-0-1000 8
