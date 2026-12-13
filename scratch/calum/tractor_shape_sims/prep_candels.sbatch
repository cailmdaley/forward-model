#!/bin/bash
#SBATCH -c 10
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/candels/prep_%j.log
# usage: sbatch prep_candels.sbatch <out dir> [extra args, e.g. --fields cosmos uds aegis]
# Decompresses each field's mosaics once, for memmap.
for D in /scratch/cmurray/tractor_sims/candels/{cosmos,uds,aegis}; do
  [ -d $D ] || continue
  cd $D
  for f in *_3dhst.v4.0.*_orig_*.fits.gz *_3dhst.v4.0.F160W_seg.fits.gz; do
    [ -e "$f" ] && { [ -e ${f%.gz} ] || gunzip -k $f & }
  done
done
wait
cd ~/research/tractor-shape-sims
~/intrinsic_alignments/.venv/bin/python prep_candels.py --out "$@" 2>&1 | grep -vi warn
