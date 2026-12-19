#!/bin/bash
#SBATCH --job-name=r1w20-balrog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w20_balrog_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 python/3.11.5 arrow
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w20/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

mkdir -p /project/6001537/cmurray/holiday_watershed/river1/logs

exec /home/cmurray/genshear/.venv/bin/python \
  /project/6001537/cmurray/holiday_watershed/narcissus-r1w20/scripts/run_r1_w20_spatial_m_balrog.py \
  --n-tiles 24 --pairs-per-bin-tile 120 --n-ladder-tiles 8 --ladder-pairs-per-bin 80 --n-workers 16
