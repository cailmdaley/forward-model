#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-compare
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12 arrow/23.0.1
source ~/ia_pylibs/venv_des/bin/activate
cd /project/6001537/cmurray/des_y6_redo/image_patch
python -P compare_desdm_cp.py
