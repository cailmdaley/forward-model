#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=render-audit-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-render/logs/render_cpu_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-render/logs/render_cpu_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model-render
mkdir -p logs results

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-16}"
export PYTHONPATH=/project/def-waerbeke/cdaley/forward-model-render/src

python -u benchmarks/render_audit.py
