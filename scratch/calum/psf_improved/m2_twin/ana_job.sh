#!/bin/bash
#SBATCH --output=/project/6001537/cmurray/psf_improved/m2_twin/logs/%x-%j.out
module load StdEnv/2023 python/3.11.5
source /home/cmurray/genshear/.venv/bin/activate
cd /project/6001537/cmurray/psf_improved/m2_twin
python analyze.py && python magbins.py
