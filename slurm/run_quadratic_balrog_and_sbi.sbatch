#!/bin/bash
#SBATCH --job-name=r3w8_quad_sbi
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w8/logs/%x-%A_%a.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-24}
MODE=${1:-prep}
N_MOCKS_SHARD=${2:-40}
N_DERIV_SHARD=${3:-3}
N_SOBOL_SHARD=${4:-60}
SHARD_ID=${SLURM_ARRAY_TASK_ID:-0}

module load StdEnv/2023 python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export HEALPY_DATAPATH=/project/6001537/cmurray/holiday_watershed/healpy_data
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-river3-w8/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$C"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

exec python -u /project/6001537/cmurray/holiday_watershed/narcissus-river3-w8/scripts/validate_unions_quadratic_balrog_and_sbi.py \
    --mode "$MODE" \
    --shard-id "$SHARD_ID" \
    --n-mocks-shard "$N_MOCKS_SHARD" \
    --n-deriv-shard "$N_DERIV_SHARD" \
    --n-sobol-shard "$N_SOBOL_SHARD" \
    --nside 512 \
    --n-part 128 \
    --box-mpc 1200.0 \
    --n-shells 16 \
    --nthreads "$C" \
    --shard-dir /project/6001537/cmurray/holiday_watershed/narcissus-river3-w8/shards \
    --out-json /project/6001537/cmurray/holiday_watershed/narcissus-river3-w8/results/unions_quadratic_balrog_and_sbi.json \
    --fig-dir /project/6001537/cmurray/holiday_watershed/figures
