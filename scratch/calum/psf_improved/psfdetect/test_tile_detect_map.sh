#!/bin/bash
#SBATCH --job-name=psfdetect-testmap
#SBATCH --output=/scratch/cmurray/psf_improved/psfdetect/logs/%x-%j.log
# End-to-end test of tile_detect under detect_kernel: coadd_psf / detect_thresh 0.8 on twin 1z2z tile 253.246, running
# the shell the workflow generated (dry/wt_tpsf.log) with its inputs rebuilt node-local: the tile image and weight,
# a merged-header sqlite and an exposure forest of the twin stamp arm's PSFEx models.
#   ~/bin/sbatch-fair -c 1 --mem=12G -t 0:40:00 test_tile_detect.sh
set -eo pipefail
module load apptainer/1.4.5
HERE=/project/6001537/cmurray/psf_improved/psfdetect; WT=$HERE/shapepipe-map
T=$SLURM_TMPDIR; R=$T/run; S=/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images
mkdir -p $R/output/run_sp_tile_Git/get_images_runner/output $R/output/run_sp_tile_Uz/uncompress_fits_runner/output \
  $R/output/run_sp_tile_Mh_exp/merge_headers_runner/output $R/output/run_sp_tile_Fe/find_exposures_runner/output $T/local
ln -s $S/SP_tiles/CFIS_simu_image-253-246.fits $R/output/run_sp_tile_Git/get_images_runner/output/CFIS_image-253-246.fits
ln -s $S/SP_tiles/CFIS_simu_weight-253-246.fits $R/output/run_sp_tile_Uz/uncompress_fits_runner/output/CFIS_weight-253-246.fits
EXPS="2365220 2365718 2365717 2364743 2362102 2362103 2364752 2364751"
printf '%s\n' $EXPS > $R/output/run_sp_tile_Fe/find_exposures_runner/output/exp_numbers-253-246.txt
for e in $EXPS; do
  d=$T/forest/${e:0:2}/$e/output/run_sp_exp_SxSePsf/psfex_runner/output; mkdir -p $d
  tar -C $d -xf /scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/exp/${e:0:2}/$e/psf/$e.tar --wildcards 'star_split_ratio_80-*.psf'
done
C() { apptainer exec --cleanenv --env PYTHONPATH=$WT/src --env OMP_NUM_THREADS=1 --bind /project --bind /scratch --bind $T --bind $T/local:/local/scratch \
  /project/6001537/cdaley/sp/containers/shapepipe-develop-240b37e4.sif "$@"; }
C python - $R/output/run_sp_tile_Mh_exp/merge_headers_runner/output/log_exp_headers-253-246.sqlite $S/SP_exp $EXPS <<'PY'
import sys, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from sqlitedict import SqliteDict
out, d, exps = sys.argv[1], sys.argv[2], sys.argv[3:]
f = SqliteDict(out); f['TILE_ID'] = '-253-246'
for e in exps:
    with fits.open(f'{d}/simu_image-{e}.fits') as h:
        f[e] = np.array([{'WCS': WCS(h[i].header), 'header': h[i].header.tostring()} for i in range(1, len(h))], dtype='O')
f.commit(); f.close(); print('headers', len(exps))
PY
G=/scratch/cmurray/psf_improved/psfdetect/dry/tile_detect_map_253.246.sh
sed -e "s|/scratch/cmurray/psf_improved/psfdetect/dry/twork/tiles/25/253.246|$R|g" \
    -e "s|/scratch/cmurray/psf_improved/psfdetect/dry/state-mp-tmap/code|$WT|g" \
    -e "s|^export SP_EXP=.*|export SP_EXP='$T/forest'|" $G > $T/job.sh
grep -n "SP_EXP=\|SP_CONFIG=\|detect_kernel.py" $T/job.sh
s=$(date +%s); C bash $T/job.sh; rc=$?; echo "rc=$rc $(( $(date +%s) - s )) s"
ls $R/detect_kernel; diff $R/detect_kernel/default_tile.sex $WT/workflow/config/cfis/default_tile.sex || true
diff $R/detect_kernel/config_tile_Sx.ini $WT/workflow/config/cfis/config_tile_Sx.ini || true
cat $R/manifests/tile_detect.json | head -30
python3 -c "import json; d=json.load(open('$R/logs/detect_kernel.json')); print({k: d[k] for k in ('kind','kernel','mean_psf','spread','n_ccd_models')})"
cmp <(grep -v '^#' $R/detect_kernel/detect.conv) <(grep -v '^#' /scratch/cmurray/psf_improved/psfdetect/kernels/twin/253.246/coadd_psf.conv) && echo "kernel identical to pilot kernel"
find $R/output/run_sp_tile_Sx -name '*.fits' | head; C python -c "
from astropy.io import fits; import glob
f = glob.glob('$R/output/run_sp_tile_Sx/sextractor_runner/output/*sexcat*.fits')[0]; h = fits.open(f); print(f, [x.name for x in h][:5], h[2].header['NAXIS2'])"
mkdir -p /scratch/cmurray/psf_improved/psfdetect/test_tile_detect_map; cp -r $R/detect_kernel $R/logs $R/manifests /scratch/cmurray/psf_improved/psfdetect/test_tile_detect_map/
