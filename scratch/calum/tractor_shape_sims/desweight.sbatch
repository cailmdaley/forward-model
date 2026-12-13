#!/bin/bash
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/desweight_%j.log
export OMP_NUM_THREADS=2
cd ~/research/tractor-shape-sims && ~/intrinsic_alignments/.venv/bin/python desweight.py ${1:-/scratch/cmurray/tractor_sims/runs/desweight.json}
