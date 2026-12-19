#!/bin/bash
#SBATCH --job-name=r3w12_hr1024
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w12/logs/%x-%A_%a.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-16}
MODE=${1:-prep}
N_PER_SHARD=${2:-30}
EXTRA_ARG=${3:-}
SHARD_ID=${SLURM_ARRAY_TASK_ID:-0}

module load StdEnv/2023 python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export HEALPY_DATAPATH=/project/6001537/cmurray/holiday_watershed/healpy_data
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-river3-w12/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$C"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$MPLCONFIGDIR"

exec python -u /project/6001537/cmurray/holiday_watershed/narcissus-river3-w12/scripts/validate_unions_highres_baryon_tarp_sbi.py \
    --mode "$MODE" \
    --shard-id "$SHARD_ID" \
    --n-per-shard "$N_PER_SHARD" \
    --nside 1024 \
    --n-part 128 \
    --box-mpc 900.0 \
    --n-shells 16 \
    --n-train 4000 \
    --n-val 400 \
    --n-test 400 \
    --nthreads "$C" \
    --shard-dir /project/6001537/cmurray/holiday_watershed/narcissus-river3-w12/shards \
    --tmp-dir "${SLURM_TMPDIR:-/tmp}" \
    --out-json /project/6001537/cmurray/holiday_watershed/narcissus-river3-w12/results/unions_highres_baryon_tarp_sbi.json \
    --fig-dir /project/6001537/cmurray/holiday_watershed/figures \
    ${EXTRA_ARG}
