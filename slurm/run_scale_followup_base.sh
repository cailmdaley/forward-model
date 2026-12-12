#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-fu-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=01:30:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fu_base_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_fu_base_%j.err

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

OUT="$WORKDIR/results/scale_followup_base.jsonl"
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

# 1. Re-run hp_map2alm_s0_pix3 at nside 2048 & 4096 with local datapath (no HTTP timeout)
for ns in 2048 4096; do
    lmax=$((2 * ns))
    for nt in 8 32 64; do
        run_case "$nt" raw --op hp_map2alm_s0_pix3 --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nruns 2
    done
done

# 2. Missing stages: glass at 2048 & 4096, narcissus at 4096 (32, 64t)
run_case 64 stages --code glass --nside 2048 --lmax 4096 --nthreads 64 --nshells 5 --ncorr 3 --nruns 2
for nt in 8 32; do
    run_case "$nt" stages --code glass --nside 2048 --lmax 4096 --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 2 --skip-solve
done

run_case 64 stages --code glass --nside 4096 --lmax 8192 --nthreads 64 --nshells 5 --ncorr 3 --nruns 2
for nt in 8 32; do
    run_case "$nt" stages --code glass --nside 4096 --lmax 8192 --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 2 --skip-solve
done

for nt in 32 64; do
    run_case "$nt" stages --code narcissus --nside 4096 --lmax 8192 --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 2
done

# 3. Missing grad scaling at nside 1024, 2048, 4096
for ns in 1024 2048; do
    lmax=$((2 * ns))
    for nt in 8 32 64; do
        run_case "$nt" grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads "$nt" --nruns 2
    done
    for s in 5 20 50; do
        run_case 64 grad --mode ckpt_stream_f64 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 2
        run_case 64 grad --mode ckpt_stream_f32 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 2
    done
    for s in 20 50; do
        run_case 64 grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 1
    done
    run_case 64 grad --mode standard_f32 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads 64 --nruns 2
done

# nside=4096 grad: thread scaling (8, 32t for S=5 standard_f64) + fixed ckpt_stream_f64/f32 for S=5, 20, 50 + standard_f32 S=5
for nt in 8 32; do
    run_case "$nt" grad --mode standard_f64 --nside 4096 --lmax 8192 --nshells 5 --nthreads "$nt" --nruns 1
done
run_case 64 grad --mode standard_f32 --nside 4096 --lmax 8192 --nshells 5 --nthreads 64 --nruns 1
for s in 5 20 50; do
    run_case 64 grad --mode ckpt_stream_f64 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
    run_case 64 grad --mode ckpt_stream_f32 --nside 4096 --lmax 8192 --nshells "$s" --nthreads 64 --nruns 1
done

echo "=== DONE scale-fu-base ===" >&2
