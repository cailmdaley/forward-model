#!/bin/bash
#SBATCH --job-name=b20_pytest
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst20_pytest_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-delta20/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

cd /project/6001537/cmurray/holiday_watershed/narcissus-delta20
exec pytest -v -o addopts="" -p no:jaxtyping -o cache_dir="${SLURM_TMPDIR:-/tmp}/pytest_cache" \
  tests/test_multiepoch_dcr_aniso.py \
  tests/test_psf.py \
  tests/test_psf_chromatic.py
