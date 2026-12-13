#!/bin/bash
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/boundary/census_%j.log
# EXP/SER boundary census: DCHISQ margins of LSx blue galaxies in the size cells, from random Tractor bricks
set -euo pipefail
cd ~/research/tractor-shape-sims
source ~/spherex-allsky/env.sh >/dev/null
python -u boundary_census.py /scratch/cmurray/tractor_sims/boundary/${2:-census.parquet} ${1:-1000}
