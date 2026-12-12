#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-base
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240G
#SBATCH --time=02:00:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_base_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_base_%j.err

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

OUT="$WORKDIR/results/scale_base.jsonl"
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

# 1. Raw transforms at nside 1024, 2048, 4096 (lmax = 2*nside), nthreads = 8, 32, 64
RAW_OPS=(
    hp_alm2map_s0 hp_alm2map_s2
    hp_map2alm_s0_pix3 hp_map2alm_s0_ring3 hp_map2alm_s0_unif3 hp_map2alm_s0_unif0 hp_map2alm_s2
    ducc_syn_s0 ducc_syn_s2 ducc_adj_s0 ducc_adj_s2
    jax_alm2map_s0 jax_alm2map_s2 jax_adj_s0 jax_adj_s2 jax_map2alm_s0_unif3 jax_map2alm_s2_unif3
)

for ns in 1024 2048 4096; do
    lmax=$((2 * ns))
    nruns=3
    if [ "$ns" -eq 4096 ]; then nruns=2; fi
    for nt in 8 32 64; do
        for op in "${RAW_OPS[@]}"; do
            run_case "$nt" raw --op "$op" --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nruns "$nruns"
        done
        run_case "$nt" jaxbind_overhead --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nruns "$nruns"
    done
done

# 2. Per-stage realization breakdown (5 shells, ncorr=3) at nside 1024, 2048, 4096
for ns in 1024 2048 4096; do
    lmax=$((2 * ns))
    nruns=3
    if [ "$ns" -eq 4096 ]; then nruns=2; fi
    for nt in 8 32 64; do
        run_case "$nt" stages --code glass --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns "$nruns"
        run_case "$nt" stages --code narcissus --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns "$nruns"
    done
done

# 3. Forward + grad scaling at nside 1024 and 2048 (5, 20, 50 shells) on 64 threads (and 8, 32 for 5 shells)
for ns in 1024 2048; do
    lmax=$((2 * ns))
    for nt in 8 32 64; do
        run_case "$nt" grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads "$nt" --nruns 2
    done
    for s in 20 50; do
        run_case 64 grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 2
        run_case 64 grad --mode ckpt_stream_f64 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 2
    done
    run_case 64 grad --mode ckpt_stream_f64 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads 64 --nruns 2
    run_case 64 grad --mode standard_f32 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads 64 --nruns 2
done

# Also nside=4096 S=5 across 8, 32, 64 threads
for nt in 8 32 64; do
    run_case "$nt" grad --mode standard_f64 --nside 4096 --lmax 8192 --nshells 5 --nthreads "$nt" --nruns 2
done

echo "=== DONE scale-base ===" >&2
