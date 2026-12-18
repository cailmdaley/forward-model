#!/bin/bash
#SBATCH --job-name=r1w20-map-cosmo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w20_map_cosmo_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w20/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

mkdir -p /project/6001537/cmurray/holiday_watershed/river1/logs

exec python /project/6001537/cmurray/holiday_watershed/narcissus-r1w20/scripts/run_r1_w20_survey_map_and_cosmo.py
