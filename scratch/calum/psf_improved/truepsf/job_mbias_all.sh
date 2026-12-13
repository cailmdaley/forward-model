#!/bin/bash
#SBATCH --job-name=truepsf-mbias
#SBATCH --output=/scratch/cmurray/psf_improved/truepsf/logs/%x-%j.log
# m for the true-PSF arm on all ten cuts (im_mbias per config), then the three-arm scoring and r.
#   ~/bin/sbatch-fair -c 8 --mem=32G -t 2:00:00 job_mbias_all.sh
set -eo pipefail
HERE=/project/6001537/cmurray/psf_improved/truepsf
for cfg in $HERE/g2c25-true-mbias-*.yaml; do
  echo "== $cfg"
  bash /project/6001537/cmurray/psf_improved/twin/job_twin.sh "$cfg" im_mbias
done
cd /project/6001537/cmurray/psf_improved/twin
module load apptainer 2>/dev/null
apptainer exec --cleanenv --bind /project --bind /scratch /scratch/cmurray/psf_improved/containers/sp_validation-pr528.sif \
  python m_grid.py $HERE/out/m_grid_true.json --arms released stamp true --table-arms stamp true \
  --pairs stamp-released stamp-true released-true --within-table shared --save-deletions $HERE/out/m_grid_true_deletions.npz
apptainer exec --cleanenv --bind /project --bind /scratch /scratch/cmurray/psf_improved/containers/sp_validation-pr528.sif \
  python $HERE/r_analysis.py $HERE/out/m_grid_true.json $HERE/out/m_grid_true_deletions.npz \
  /project/6001537/cmurray/psf_improved/out/twin/m_grid.json $HERE/out
