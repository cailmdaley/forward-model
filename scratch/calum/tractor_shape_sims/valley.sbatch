#!/bin/bash
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/valley_%j.log
cd ~/research/tractor-shape-sims
~/intrinsic_alignments/.venv/bin/python candels_valley.py /scratch/cmurray/tractor_sims/purity_red/valley 2>&1 | grep -vi warn
