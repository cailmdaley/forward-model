#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-grad-hi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1400G
#SBATCH --time=02:30:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_grad_hi_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_grad_hi_%j.err

set -uo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-scale
VENV=/project/def-waerbeke/cdaley/forward-model/.venv
cd "$WORKDIR"
mkdir -p logs results plots

module load python/3.12.4
source "$VENV/bin/activate"

export PYTHONPATH="$WORKDIR/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HEALPY_DATAPATH="$WORKDIR/.healpy_data"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$MPLCONFIGDIR"

OUT="$WORKDIR/results/scale_grad_hi.jsonl"
: > "$OUT"

run_case() {
    local nt="$1"
    shift
    echo "[$(date +%H:%M:%S)] nt=$nt $*" >&2
    local line
    if line=$(OMP_NUM_THREADS="$nt" \
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        python -u "$WORKDIR/benchmarks/scale_bench.py" "$@" | grep '^JSON_RESULT:'); then
        echo "${line#JSON_RESULT:}" >> "$OUT"
    else
        echo "{\"status\":\"failed\",\"nthreads\":$nt,\"args\":\"$*\"}" >> "$OUT"
    fi
}

echo "=== Host: $(hostname) ===" >&2
lscpu | grep -E "Model name|CPU\(s\):|Socket|NUMA" >&2 || true

# 1. nside=4096, lmax=8192: 5, 20, 50 shells across modes (64 threads)
for s in 5 20 50; do
    run_case 64 grad --mode standard_f64 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f64 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode standard_f32 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
done

# 2. nside=8192, lmax=16384: 5, 20 shells standard_f64; 5, 20, 50 ckpt_stream_f64 & f32 (64 threads)
for s in 5 20; do
    run_case 64 grad --mode standard_f64 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
done
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode standard_f32 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
done

# 3. nside=8192, lmax=8192: 5, 20 shells standard_f64 and ckpt_stream_f64 (64 threads)
for s in 5 20; do
    run_case 64 grad --mode standard_f64 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
done

echo "=== DONE scale-grad-hi ===" >&2
