#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/devgap/stars_%j.log
# Free-fit Gaia stars (18 < G < 21) in the sims' three bricks and 120 random DR10-south bricks: DR10's type for them
set -euo pipefail
cd ~/research/tractor-shape-sims
source ~/spherex-allsky/env.sh >/dev/null
python -u star_census.py /scratch/cmurray/tractor_sims/devgap/stars.parquet 120
