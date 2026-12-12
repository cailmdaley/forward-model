#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-paint-bench2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-paint/logs/bench2_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-paint/logs/bench2_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model-paint
mkdir -p logs docs/plots results

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

export PYTHONPATH=/project/def-waerbeke/cdaley/forward-model-paint/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-16}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data

OUT_JSONL=results/paint_bench_extra.jsonl
rm -f "$OUT_JSONL"

run_case() {
    echo ">>> $*"
    LINE=$(python -u benchmarks/bench_paint_scale.py --nthreads 16 "$@" | tail -n 1)
    echo "$LINE" | tee -a "$OUT_JSONL"
}

echo "=== Unchunked float64 at N=1e8 (lmax=2048 and 8192) ==="
run_case --lmax 2048 --npts 100000000 --dtype float64 --reduced-shear
run_case --lmax 8192 --npts 100000000 --dtype float64 --reduced-shear

echo "=== UNIONS 4-bin 1.4e8 unchunked per bin (block_size=None, 1 SHT setup/bin) ==="
run_case --lmax 8192 --npts 140000000 --dtype float32 --nbins 4 --reduced-shear
run_case --lmax 8192 --npts 140000000 --dtype float32 --nbins 4
run_case --lmax 8192 --npts 140000000 --dtype float64 --nbins 4 --reduced-shear
run_case --lmax 8192 --npts 140000000 --dtype float64 --nbins 4

echo "=== Compare float32 vs float64 at lmax=8192, N=1e6 and 1e7 ==="
run_case --lmax 8192 --npts 1000000 --dtype float32 --reduced-shear
run_case --lmax 8192 --npts 10000000 --dtype float32 --reduced-shear

export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/matplotlib
mkdir -p "$MPLCONFIGDIR"
python -u benchmarks/plot_scaling.py
