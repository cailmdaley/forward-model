#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/analyse_colour_%j.log
# usage: sbatch analyse_colour.sbatch [outdir]
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
DESW=$R/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python analyse_colour.py \
   --grid $R/grid_colour_a.jsonl $R/grid_colour_b.jsonl --v2 $R/grid_v2_decals.jsonl \
   --out /scratch/cmurray/tractor_sims/${1:-colour} 2>&1 | grep -vi warn
