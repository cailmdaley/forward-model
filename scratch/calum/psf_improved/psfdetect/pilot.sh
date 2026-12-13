#!/bin/bash
#SBATCH --job-name=psfdetect-pilot
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
# Pilot of the river's psf-detect branch, detection only (SExtractor as tile_detect runs it, catalogue columns
# without VIGNET, no join, no post-processing):
#   real g2c25 tile 253.246 and all 25 tiles of the twin's no-shear sim 1z2z, each with the round default
#   (gauss_3.0_7x7) and with the per-tile kernels coadd_psf and gauss3_psf_e over a threshold scan.
#   ~/bin/sbatch-fair -c 16 --mem=64G -t 3:00:00 pilot.sh
set -eo pipefail
module load apptainer/1.4.5
HERE=/project/6001537/cmurray/psf_improved/psfdetect
WT=$HERE/shapepipe
CFG=$WT/workflow/config/cfis
SIF=/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif
OUT=/scratch/cmurray/psf_improved/psfdetect
TMP=$SLURM_TMPDIR
NP=${SLURM_CPUS_PER_TASK:-16}
C() { apptainer exec --cleanenv --env PYTHONPATH=$WT/src --env OMP_NUM_THREADS=1 --bind /project --bind /scratch --bind $TMP $SIF "$@"; }
export -f C; export SIF WT TMP
mkdir -p $OUT/kernels/real $OUT/kernels/twin $OUT/cats $TMP/psf_real $TMP/psf_twin

# PSFEx models (0.7 px) of the real stamp campaign and of the twin's stamp arm (1z2z)
RP=/scratch/cmurray/psf_improved/cache/campaign/5f99f071450b/products/exp
TP=/scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/exp
for t in $RP/*/*/psf/*.tar; do tar -C $TMP/psf_real -xf $t --wildcards 'star_split_ratio_80-*.psf'; done
for t in $TP/*/*/psf/*.tar; do tar -C $TMP/psf_twin -xf $t --wildcards 'star_split_ratio_80-*.psf'; done
echo "psf models: $(ls $TMP/psf_real | wc -l) real, $(ls $TMP/psf_twin | wc -l) twin"

C python $HERE/conv_orientation.py $TMP $CFG/default_tile.sex $HERE/pilot.param

TILES=$(cat /project/6001537/cmurray/psf_improved/regions/g2c25.txt)
C python $HERE/pilot_kernel.py real $TMP/psf_real $OUT/kernels/real 253.246 > $OUT/kernels/real.log 2>&1 &
echo $TILES | tr ' ' '\n' | split -n r/5 - $TMP/tl.
for f in $TMP/tl.*; do C python $HERE/pilot_kernel.py twin $TMP/psf_twin $OUT/kernels/twin $(cat $f) > $f.log 2>&1 & done
wait
cat $OUT/kernels/real.log $TMP/tl.*.log | grep -v WARN | tee $OUT/kernels/kernels.log

# images: the real weight is tile-compressed; uncompress it node-local
C python -c "
from astropy.io import fits
fits.PrimaryHDU(fits.getdata('/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.253.246.r.weight.fits.fz', 1)).writeto('$TMP/w-253.246.fits')"

# job list: mode tile kernel-name conv thresh
{
  for th in 0.9 1.0 1.1; do echo "real 253.246 round $CFG/gauss_3.0_7x7.conv $th"; done
  for th in 0.5 0.6 0.7 0.8 0.9 1.0 1.2; do echo "real 253.246 coadd_psf $OUT/kernels/real/253.246/coadd_psf.conv $th"; done
  for th in 0.8 0.9 1.0 1.1; do echo "real 253.246 gauss3_psf_e $OUT/kernels/real/253.246/gauss3_psf_e.conv $th"; done
  for t in $TILES; do
    for th in 0.9 1.0 1.1; do echo "twin $t round $CFG/gauss_3.0_7x7.conv $th"; done
    for th in 0.5 0.6 0.7 0.8 0.9 1.0 1.2; do echo "twin $t coadd_psf $OUT/kernels/twin/$t/coadd_psf.conv $th"; done
    for th in 0.8 0.9 1.0 1.1; do echo "twin $t gauss3_psf_e $OUT/kernels/twin/$t/gauss3_psf_e.conv $th"; done
  done
} > $TMP/jobs.txt
echo "$(wc -l < $TMP/jobs.txt) SExtractor runs"

runsx() {
  read mode t k conv th <<< "$1"
  if [ $mode = real ]; then
    img=/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.$t.r.fits; w=$TMP/w-$t.fits
  else
    td=${t/./-}; S=/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_tiles
    img=$S/CFIS_simu_image-$td.fits; w=$S/CFIS_simu_weight-$td.fits
  fi
  out=/scratch/cmurray/psf_improved/psfdetect/cats/$mode-$t-$k-$th.fits
  [ -s $out ] && return 0
  s=$(date +%s)
  C source-extractor $img -c $WT/workflow/config/cfis/default_tile.sex -PARAMETERS_NAME /project/6001537/cmurray/psf_improved/psfdetect/pilot.param \
    -FILTER_NAME $conv -DETECT_THRESH $th -WEIGHT_IMAGE $w -CATALOG_TYPE FITS_1.0 -CATALOG_NAME $TMP/$mode-$t-$k-$th.fits \
    -CHECKIMAGE_TYPE NONE -VERBOSE_TYPE QUIET -MEMORY_PIXSTACK 6000000 2>&1 | grep -v "WARNING: While bind" | sed "s|^|[$mode $t $k $th] |" || true
  mv $TMP/$mode-$t-$k-$th.fits $out
  echo "$mode $t $k $th $(( $(date +%s) - s )) s"
}
export -f runsx
xargs -P $NP -I{} bash -c 'runsx "{}"' < $TMP/jobs.txt > $OUT/sx_times.log 2>&1
echo "done: $(ls $OUT/cats | wc -l) catalogues"; tail -3 $OUT/sx_times.log
