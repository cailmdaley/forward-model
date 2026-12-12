#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fm-speed-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-speed/logs/val_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-speed/logs/val_%j.err

set -euo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-speed
cd "$WORKDIR"
mkdir -p logs results

module load python/3.12.4
source .venv/bin/activate

export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8"
export HEALPY_DATAPATH=$WORKDIR/.healpy_data

echo "Node: $(hostname)"
echo "=== 1. Run pytest on speed, sht, lognormal, lensing, cmb, paint ==="
pytest -v tests/test_speed_features.py tests/test_sht.py tests/test_lognormal.py tests/test_lensing.py tests/test_cmb.py tests/test_paint.py

echo "=== 2. Run validate_speed.py ==="
export OMP_NUM_THREADS=32
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=32"
python -u benchmarks/validate_speed.py
echo "=== DONE ==="
