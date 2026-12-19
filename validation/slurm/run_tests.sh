#!/bin/bash
#SBATCH --job-name=narcissus-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/tests_%j.out

# Submit from the repository root: sbatch --account=<account> validation/slurm/run_tests.sh [pytest args]
# VENV names the virtual environment (default: .venv in the repository root).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.4 arrow
source "${VENV:-.venv}/bin/activate"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1  # Narval's FlexiBLAS backend is BLIS: threaded small LAPACK calls cost milliseconds each
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"
export HEALPY_DATAPATH="${HEALPY_DATAPATH:-$PWD/.healpy_data}"
export MPLCONFIGDIR=$SLURM_TMPDIR/matplotlib
mkdir -p "$MPLCONFIGDIR"

pytest -v "${@:-tests/}"
