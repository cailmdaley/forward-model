#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/census_%j.log
# Red LSx census for the class make-up: every red object with a shape, and REX, at any size, in 1000 random bricks
set -euo pipefail
cd ~/research/tractor-shape-sims
source ~/spherex-allsky/env.sh >/dev/null
COLOUR=red KEEP_REX=1 SMIN=0 SMAX=6 python -u boundary_census.py /scratch/cmurray/tractor_sims/boundary/census_red.parquet 1000
