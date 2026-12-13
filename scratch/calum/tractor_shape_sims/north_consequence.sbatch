#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/north_consequence_%j.log
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
DESW=$R/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python north_consequence.py $R/grid_v2_decals.jsonl $R/grid_v2_des.jsonl \
   --north $R/grid_north.jsonl --out /scratch/cmurray/tractor_sims/north/consequence 2>&1 | grep -vi warn
