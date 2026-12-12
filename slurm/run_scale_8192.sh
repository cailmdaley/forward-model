#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=scale-8192
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=480G
#SBATCH --time=02:30:00
#SBATCH --constraint=rome
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_8192_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-scale/logs/scale_8192_%j.err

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

OUT="$WORKDIR/results/scale_8192.jsonl"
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

# 1. Raw transforms + jaxbind overhead at nside=8192, lmax=16384 and lmax=8192
RAW_OPS=(
    hp_alm2map_s0 hp_alm2map_s2
    hp_map2alm_s0_ring3 hp_map2alm_s0_unif3 hp_map2alm_s0_unif0 hp_map2alm_s2
    ducc_syn_s0 ducc_syn_s2 ducc_adj_s0 ducc_adj_s2
    jax_alm2map_s0 jax_alm2map_s2 jax_adj_s0 jax_adj_s2 jax_map2alm_s0_unif3 jax_map2alm_s2_unif3
)

for lmax in 16384 8192; do
    for nt in 8 32 64; do
        for op in "${RAW_OPS[@]}"; do
            run_case "$nt" raw --op "$op" --nside 8192 --lmax "$lmax" --nthreads "$nt" --nruns 1
        done
        run_case "$nt" jaxbind_overhead --nside 8192 --lmax "$lmax" --nthreads "$nt" --nruns 1
    done
done

# 2. Per-stage realization breakdown (5 shells, ncorr=3) at nside=8192, lmax=16384 and lmax=8192
for lmax in 16384 8192; do
    for nt in 8 32 64; do
        run_case "$nt" stages --code glass --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1
        run_case "$nt" stages --code narcissus --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1
    done
done

echo "=== DONE scale-8192 ===" >&2
