#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-fin-8192
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fin_8192_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fin_8192_%j.err

set -uo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-scale
VENV=/project/def-waerbeke/cdaley/forward-model/.venv
cd "$WORKDIR"

module load python/3.12.4
source "$VENV/bin/activate"

export PYTHONPATH="$WORKDIR/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HEALPY_DATAPATH="$WORKDIR/.healpy_data"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$MPLCONFIGDIR"

OUT="$WORKDIR/results/scale_final_8192.jsonl"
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

# 1. Missing stages at nside=8192, lmax=8192
run_case 32 stages --code glass --nside 8192 --lmax 8192 --nthreads 32 --nshells 5 --ncorr 3 --nruns 1 --skip-solve
run_case 64 stages --code glass --nside 8192 --lmax 8192 --nthreads 64 --nshells 5 --ncorr 3 --nruns 1 --skip-solve
run_case 64 stages --code narcissus --nside 8192 --lmax 8192 --nthreads 64 --nshells 5 --ncorr 3 --nruns 1 --skip-solve

# 2. Grad at nside=8192, lmax=16384 (64 threads)
run_case 64 grad --mode standard_f32 --nside 8192 --lmax 16384 --nshells 5 --nthreads 64 --nruns 1
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
done

# 3. Grad at nside=8192, lmax=8192 (64 threads)
run_case 64 grad --mode standard_f64 --nside 8192 --lmax 8192 --nshells 5 --nthreads 64 --nruns 1
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
done

echo "=== DONE scale-fin-8192 ===" >&2
