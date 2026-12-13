#!/bin/bash
#SBATCH --job-name=psfdetect-map
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
# Pilot of coadd_psf_map, detection only: per tile, the detection image (tile x local coadd PSF), then SExtractor in
# dual-image mode (detect on it with FILTER N, measure on the tile, tile weight on both) over a threshold scan in
# sigmas of the filtered image. Real tile 253.246 and the twin's 25 1z2z tiles. Catalogues to cats/<mode>-<t>-map-<th>.fits.
#   ~/bin/sbatch-fair -c 16 --mem=96G -t 2:00:00 pilot_map.sh
set -eo pipefail
module load apptainer/1.4.5
export HERE=/project/6001537/cmurray/psf_improved/psfdetect WT=/project/6001537/cmurray/psf_improved/psfdetect/shapepipe-map
export SIF=/project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif TMP=$SLURM_TMPDIR OUT=/scratch/cmurray/psf_improved/psfdetect
mkdir -p $TMP/psf_twin $OUT/share
for t in /scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/exp/*/*/psf/*.tar; do tar -C $TMP/psf_twin -xf $t --wildcards 'star_split_ratio_80-*.psf'; done
C() { apptainer exec --cleanenv --env PYTHONPATH=$WT/src --env OMP_NUM_THREADS=1 --bind /project --bind /scratch --bind $TMP $SIF "$@"; }
export -f C
C python -c "
from astropy.io import fits
fits.PrimaryHDU(fits.getdata('/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.253.246.r.weight.fits.fz', 1)).writeto('$TMP/w-253.246.fits')"
one() {
  mode=$1; t=$2; s=$(date +%s)
  C python $HERE/pilot_map.py $mode $t $TMP $TMP/psf_twin 2>&1 | grep -v "While bind\|RADECSYS"
  [ -f $TMP/share-$t.npz ] && mv $TMP/share-$t.npz $OUT/share/
  if [ $mode = real ]; then img=/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.$t.r.fits; w=$TMP/w-$t.fits
  else td=${t/./-}; S=/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_tiles; img=$S/CFIS_simu_image-$td.fits; w=$S/CFIS_simu_weight-$td.fits; fi
  b=$(( $(date +%s) - s ))
  for th in 3.5 4.0 4.5 5.0 5.5 6.0; do
    C source-extractor $TMP/det-$mode-$t.fits,$img -c $WT/workflow/config/cfis/default_tile.sex -PARAMETERS_NAME $HERE/pilot.param \
      -FILTER N -DETECT_THRESH $th -WEIGHT_IMAGE $w,$w -CATALOG_TYPE FITS_1.0 -CATALOG_NAME $TMP/$mode-$t-map-$th.fits \
      -CHECKIMAGE_TYPE NONE -VERBOSE_TYPE QUIET 2>&1 | grep -v "While bind" | sed "s|^|[$mode $t $th] |" || true
    mv $TMP/$mode-$t-map-$th.fits $OUT/cats/
  done
  rm -f $TMP/det-$mode-$t.fits
  echo "$mode $t built ${b}s total $(( $(date +%s) - s ))s"
}
export -f one
{ echo "real 253.246"; for t in $(cat /project/6001537/cmurray/psf_improved/regions/g2c25.txt); do echo "twin $t"; done; } | \
  xargs -P 13 -L 1 bash -c 'one $0 $1' > $OUT/map_times.log 2>&1
tail -5 $OUT/map_times.log; ls $OUT/cats/*-map-* | wc -l
