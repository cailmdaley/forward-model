#!/bin/bash
# Sample A for p3ab400, chunk by chunk, in two chains so at most ~2 chunks of pass-1 tars (0.9 GB per exposure) exist:
#   pass 1 (chunk i) -> select_A on the exposures chunk i is first to hold -> delete chunk i's tars -> pass 1 (chunk i+2) ...
# Usage: bash chain_p3ab400.sh FIRST_A FIRST_B  (chunk numbers starting each chain; each chain steps by 2 to 15)
#        Set AFTER=<jobid> to make each chain's first pass 1 wait on that job.
set -euo pipefail
cd /project/6001537/cmurray/psf_improved/sampleA
S=/scratch/cmurray/psf_improved/sampleA
SUB=$S/pass1_p3ab400_submit.sh
for start in "$@"; do
  dep="${AFTER:+--dependency=afterany:$AFTER}"
  for ((i=start; i<16; i+=2)); do
    n=$(printf %02d $i)
    line=$(sed -n "$((i+1))p" $SUB)
    p1=$(eval "${line/sbatch-fair /sbatch-fair $dep --parsable }" | tail -1)
    sel=$(~/bin/sbatch-fair --parsable --dependency=afterok:$p1 -c 1 --mem=12G -t 1:00:00 --job-name=sampleA-sel-c$n \
          --export=ALL,EXPDIR=/project/def-mjhudson/unions-wl/exposures job.sh select_A.py $S/pass1_p3ab400/chunk-$n \
          $S/gaia_p3ab400.npz p3ab400/exposures_c$n.csv $S/p3ab400/sampleA_c$n.fits --then-delete-tars | tail -1)
    echo "chunk $n: pass1 $p1, select $sel"
    dep="--dependency=afterany:$sel"
  done
done
