#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:40:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/smoke_%j.log
# usage: sbatch smoke.sbatch "<brick struct res snr noise>" ["..."]   (one smoke.py run per quoted argument)
cd ~/research/tractor-shape-sims
for a in "$@"; do echo "=== $a"; ./apptainer.sh smoke.py $a 2>&1 | grep -v -E "Saturmap|Satmap"; done
