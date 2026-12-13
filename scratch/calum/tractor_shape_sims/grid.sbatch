#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/grid_%j.log
# usage: [STRUCTS="exp_q50 bd10"] sbatch grid.sbatch <out.jsonl> <bricks...>   (resumes: finished configurations are skipped)
cd ~/research/tractor-shape-sims
out=$1; shift
./apptainer.sh run.py --out $out --bricks "$@" \
   --structs ${STRUCTS:-exp_q50 exp_q30 bd10 bd30 twist30 egrad dev_q70} \
   --res 0.25 0.35 0.5 0.7 1.0 1.4 2.0 2.8 4.0 5.6 8.0 --snr 30 60 120 240 480 960 --noise 12 --procs 94 2>&1 | grep -v -E "Saturmap|Satmap"
