#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/devgap/env_%j.log
# Neighbour light around red and blue census galaxies (census_env.py)
set -euo pipefail
cd ~/research/tractor-shape-sims
source ~/spherex-allsky/env.sh >/dev/null
D=/scratch/cmurray/tractor_sims
python -u census_env.py $D/boundary/census_red.parquet $D/devgap/env_red.parquet 250
python -u census_env.py $D/boundary/census_all.parquet $D/devgap/env_blue.parquet 250
