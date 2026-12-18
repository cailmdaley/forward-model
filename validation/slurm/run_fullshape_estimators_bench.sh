#!/bin/bash
#SBATCH --job-name=narc-fs-est
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/fullshape_estimators_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs validation/results docs/figures

module load python/3.12.4 gsl/2.7 mpi4py arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate

export PYTHONPATH="$PWD/src:/scratch/cmurray/narcissus_fullshape/bench_pkgs:${PYTHONPATH:-}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$MPLCONFIGDIR"

echo "=== 1. Running fullshape estimators & covariance unit tests ==="
pytest -v tests/test_fullshape_estimators_and_cov.py

echo "=== 2. Running parity & timing benchmarks vs pypower / pycorr / Corrfunc ==="
python validation/benchmark_fullshape_estimators.py \
    --out validation/results/fullshape_estimators_bench.json \
    --fig docs/figures/fullshape_estimators_parity.png \
    --nmesh 128 \
    --nthreads "$SLURM_CPUS_PER_TASK"

echo "=== DONE ==="
