#!/bin/bash
#SBATCH --job-name=r1w19-mab-balrog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w19_mab_balrog_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 python/3.11.5 arrow
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w19/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

mkdir -p /project/6001537/cmurray/holiday_watershed/river1/logs

exec /home/cmurray/genshear/.venv/bin/python \
  /project/6001537/cmurray/holiday_watershed/narcissus-r1w19/scripts/run_r1_w19_tomographic_balrog_mab.py \
  --n-tiles 20 --pairs-per-bin-tile 150 --n-workers 16
