#!/bin/bash
#SBATCH --job-name=db25-pytest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst25_pytest_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-db25/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

cd /project/6001537/cmurray/holiday_watershed/narcissus-db25
pytest -v -o cache_dir="${SLURM_TMPDIR}/pytest_cache" \
  tests/test_proper_motion_forensics.py \
  tests/test_psf.py \
  tests/test_psf_chromatic.py
