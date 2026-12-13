#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-gate
#SBATCH --time=0:30:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=1
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: sbatch gate.sbatch TILE [match_gate.py args]   -> data/TILE/gate/gate.json
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
python match_gate.py "$@"
