#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 1:30:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/analyse_v2_%j.log
# second grid: main analysis at the Y6 weight width, then the bound at 1.2" and 3.0"
set -e
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
PY=~/intrinsic_alignments/.venv/bin/python
export DESW=$R/desweight_v2.json
for w in 2.0 1.2 3.0; do
  o=/scratch/cmurray/tractor_sims/analysis_v2; [ $w = 2.0 ] || o=${o}_w$w
  DES_W=$w $PY analyse.py --grid $R/grid_v2_decals.jsonl $R/grid_v2_des.jsonl --out $o
  $PY gradient_bound.py $o
done
