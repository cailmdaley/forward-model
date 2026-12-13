#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/real_grid_%j.log
# usage: sbatch real_grid.sbatch <truth dir> <out.jsonl> [brick]   (resumes: finished configurations are skipped)
cd ~/research/tractor-shape-sims
./apptainer.sh run_real.py --truth $1 --out $2 --brick ${3:-0267p062} \
   --res 0.5 0.7 1.0 1.4 2.0 2.8 4.0 --snr 30 60 120 240 480 --noise 6 --procs 94 2>&1 | grep -v -E "Saturmap|Satmap"
