#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/candels/grid_%j.log
# usage: sbatch candels_grid.sbatch <truth dir> <out prefix> [brick]
# The four-band truths, then the same galaxies with their r image in every band (--mono), same seeds and so
# the same noise. Resumes: finished configurations are skipped. MODES=multi skips the one-image control.
cd ~/research/tractor-shape-sims
G="--res 0.5 0.7 1.0 1.4 2.0 2.8 4.0 --snr 30 60 120 240 480 --noise 6 --procs 94"
for m in ${MODES:-multi mono}; do
  F=""; [ $m = mono ] && F=--mono
  ./apptainer.sh run_real.py --truth $1 --out $2_$m.jsonl --brick ${3:-0267p062} $G $F 2>&1 | grep -v -E "Saturmap|Satmap"
done
