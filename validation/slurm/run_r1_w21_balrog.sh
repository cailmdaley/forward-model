#!/bin/bash
#SBATCH --job-name=r1w21-balrog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w21_balrog_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 python/3.11.5 arrow
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w21/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

mkdir -p /project/6001537/cmurray/holiday_watershed/river1/logs

exec /home/cmurray/genshear/.venv/bin/python \
  /project/6001537/cmurray/holiday_watershed/narcissus-r1w21/scripts/run_r1_w21_empirical_survey_and_balrog.py \
  --n-per-quartile 4 --n-p95 4 --ladder-stacks-per-rung 4 --pairs-per-bin-stack 40 --n-workers 8
