#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/candels/analyse_%j.log
# usage: [EXTRA=--no-consequence] sbatch analyse_candels.sbatch [grid prefix] [out dir] [prod prefix] [truth dir]
# The one-image control (<grid prefix>_mono.jsonl) is used when it exists.
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
C=/scratch/cmurray/tractor_sims/candels
G=${1:-$C/grid}
MONO=""; [ -e ${G}_mono.jsonl ] && MONO="--mono ${G}_mono.jsonl"
DESW=$R/desweight_v2.json ~/intrinsic_alignments/.venv/bin/python analyse_candels.py --multi ${G}_multi.jsonl $MONO \
   --truth ${4:-$C/truth_sf} --v2 $R/grid_v2_decals.jsonl $R/grid_v2_des.jsonl --real $R/real_discs.jsonl \
   --out ${2:-$C/an} ${3:+--prod $3} $EXTRA 2>&1 | grep -vi warn
