#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/analyse_prod_%j.log
# usage: sbatch analyse_prod.sbatch <prod.jsonl> <outdir>
cd ~/research/tractor-shape-sims
DESW=/scratch/cmurray/tractor_sims/runs/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python analyse_prod.py $1 --out $2 2>&1 | grep -vi warn
