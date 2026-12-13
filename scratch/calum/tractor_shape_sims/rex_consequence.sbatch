#!/bin/bash
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/rex/cons_%j.log
# The size verdict with the two-sided REX edge (rex_consequence.py)
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
X=/scratch/cmurray/tractor_sims/rex
DESW=$R/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python rex_consequence.py $X/an/rex_summary.json \
  /scratch/cmurray/tractor_sims/boundary/an/boundary_summary.json $R/grid_v2_decals.jsonl $X/cons 2>&1 | grep -vi warn
