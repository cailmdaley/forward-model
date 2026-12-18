#!/bin/bash
#SBATCH --job-name=narcissus
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/run_%j.out

# Runs any command in the narcissus environment on one node.
# Submit from the repository root, setting the resources the command needs:
#   sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=00:45:00 validation/slurm/run.sh python validation/validate_theory.py
# For a GPU, add e.g. --gpus=a100_1g.5gb:1 and --export=ALL,MODULES="python/3.12.4 cuda/12.6",VENV=<gpu venv>.
# VENV names the virtual environment (default: .venv in the repository root).
# MODULES lists the modules to load (default: python/3.12.4 arrow).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

module load ${MODULES:-python/3.12.4 arrow}
source "${VENV:-.venv}/bin/activate"

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1  # Narval's FlexiBLAS backend is BLIS: threaded small LAPACK calls cost milliseconds each
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HEALPY_DATAPATH="${HEALPY_DATAPATH:-$PWD/.healpy_data}"
export MPLCONFIGDIR=$SLURM_TMPDIR/matplotlib
mkdir -p "$MPLCONFIGDIR" validation/results docs/figures

echo "node: $(hostname)  cpus: $SLURM_CPUS_PER_TASK  command: $*"
"$@"
