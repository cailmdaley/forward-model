#!/bin/bash
#SBATCH --job-name=r3w4_nbody_b2pt
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/logs/%x-%A_%a.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-24}
MODE=${1:-prep}
SHARD_ID=${SLURM_ARRAY_TASK_ID:-0}
module load StdEnv/2023 python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export HEALPY_DATAPATH=/project/6001537/cmurray/holiday_watershed/healpy_data
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$C"
exec python -u /project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/scripts/validate_unions_nbody_beyond2pt_crowding.py \
    --mode "$MODE" \
    --shard-id "$SHARD_ID" \
    --n-shards 6 \
    --n-prep-mocks 8 \
    --n-mocks-shard 40 \
    --n-deriv-shard 3 \
    --nside 512 \
    --n-part 128 \
    --box-mpc 1200.0 \
    --n-shells 12 \
    --nthreads "$C" \
    --shard-dir /project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/results/shards \
    --out-json /project/6001537/cmurray/holiday_watershed/narcissus-river3-w4/results/unions_nbody_beyond2pt_crowding.json \
    --fig-dir /project/6001537/cmurray/holiday_watershed/figures
