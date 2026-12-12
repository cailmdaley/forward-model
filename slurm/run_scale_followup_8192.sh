#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-fu-8192
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=02:00:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fu_8192_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fu_8192_%j.err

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

OUT="$WORKDIR/results/scale_followup_8192.jsonl"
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

# 1. Finish remaining 6 ops at nside=8192, lmax=8192, nt=64
for op in jax_alm2map_s0 jax_alm2map_s2 jax_adj_s0 jax_adj_s2 jax_map2alm_s0_unif3 jax_map2alm_s2_unif3; do
    run_case 64 raw --op "$op" --nside 8192 --lmax 8192 --nthreads 64 --nruns 1
done
run_case 64 jaxbind_overhead --nside 8192 --lmax 8192 --nthreads 64 --nruns 1

# 2. Per-stage realization breakdown at nside=8192, lmax=16384 and lmax=8192 (skip glass solve at 16384; run narcissus solve at 64t)
for lmax in 16384 8192; do
    for nt in 8 32 64; do
        if [ "$nt" -eq 64 ]; then
            run_case "$nt" stages --code narcissus --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1
        else
            run_case "$nt" stages --code narcissus --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1 --skip-solve
        fi
        run_case "$nt" stages --code glass --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1 --skip-solve
    done
done

# 3. Grad scaling at nside=8192:
#    - lmax=16384: standard_f32 (S=5), ckpt_stream_f64 (S=5, 20, 50), ckpt_stream_f32 (S=5, 20, 50)
#    - lmax=8192:  standard_f64 (S=5), ckpt_stream_f64 (S=5, 20, 50), ckpt_stream_f32 (S=5, 20, 50)
run_case 64 grad --mode standard_f32 --nside 8192 --lmax 16384 --nshells 5 --nthreads 64 --nruns 1
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
done

run_case 64 grad --mode standard_f64 --nside 8192 --lmax 8192 --nshells 5 --nthreads 64 --nruns 1
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 8192 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
done

echo "=== DONE scale-fu-8192 ===" >&2
