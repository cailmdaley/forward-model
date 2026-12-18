#!/bin/bash
#SBATCH --job-name=r1w18-s2-balrog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/river1/logs/r1w18_s2_balrog_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 python/3.11.5 arrow
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-r1w18/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=16"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

exec /home/cmurray/genshear/.venv/bin/python \
  /project/6001537/cmurray/holiday_watershed/narcissus-r1w18/scripts/run_r1_w18_unified_v22_balrog_closure.py \
  --n-tiles 20 --pairs-per-bin-tile 50 --n-workers 16
