#!/bin/bash
#SBATCH --job-name=indep-gate
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/indep-gate-%j.out
set -e
cd /project/6001537/cmurray/des_y6_redo/image_patch
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
source .venv/bin/activate
export OMP_NUM_THREADS=1
python verify/indep_gate.py
