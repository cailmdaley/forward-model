#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/analyse_real_%j.log
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
DESW=$R/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python analyse_real.py $R/${1:-real_discs.jsonl} \
   --v2 $R/grid_v2_decals.jsonl $R/grid_v2_des.jsonl --out /scratch/cmurray/tractor_sims/real/${2:-discs} 2>&1 | grep -vi warn
