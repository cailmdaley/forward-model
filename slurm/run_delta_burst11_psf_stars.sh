#!/bin/bash
#SBATCH --job-name=delta11-psf-stars
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:25:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst11_psf_stars_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-delta11/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HEALPY_DATAPATH="/project/6001537/cmurray/holiday_watershed/healpy_data"

python /project/6001537/cmurray/holiday_watershed/narcissus-delta11/scripts/run_delta_burst11_megacam_psf_stars.py
