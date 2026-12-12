#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-cloe-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/val_cloelib_%j.out
#SBATCH --error=logs/val_cloelib_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-/project/def-waerbeke/cdaley/forward-model}"
mkdir -p logs results docs/plots

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-8}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data
export MPLCONFIGDIR=/tmp/mpl_${SLURM_JOB_ID}
mkdir -p "$MPLCONFIGDIR"

python -u benchmarks/validate_cloelib_theory.py
