#!/bin/bash
#SBATCH --account=def-waerbeke_gpu
#SBATCH --job-name=render-bench-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=a100_1g.5gb:1
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-render/logs/render_gpu_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-render/logs/render_gpu_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model-render
mkdir -p logs results

module load python/3.12.4 cuda/12.6
source /scratch/cdaley/narcissus-render-gpu-venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=/project/def-waerbeke/cdaley/forward-model-render/src

nvidia-smi || true
python -u benchmarks/render_gpu_bench.py
