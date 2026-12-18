#!/bin/bash
#SBATCH --job-name=r1w19-pytest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w19_pytest_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w19/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

mkdir -p /project/6001537/cmurray/holiday_watershed/river1/logs

cd /project/6001537/cmurray/holiday_watershed/narcissus-r1w19
pytest -v -o cache_dir="${SLURM_TMPDIR}/pytest_cache" \
  tests/test_unions_tomographic_blending.py
