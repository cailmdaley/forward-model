#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-paint-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-paint/logs/val_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-paint/logs/val_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model-paint
mkdir -p logs docs/plots results

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

export PYTHONPATH=/project/def-waerbeke/cdaley/forward-model-paint/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-8}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/matplotlib
mkdir -p "$MPLCONFIGDIR"

echo "=== Running unit tests ==="
pytest -v tests/test_paint.py

echo "=== Running validation suite (1)-(4) ==="
python -u benchmarks/validate_paint.py
