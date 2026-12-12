#!/bin/bash
# Scaling sweep (isolated transforms, per-stage realisation, forward and reverse mode) up to nside 8192.
# Usage (from the repository root, inside slurm/run.sh): bash scripts/bench_scaling.sh {base|8192}
# Appends one JSON line per case to results/scale_<set>.jsonl; plot with scripts/plot_scaling.py.
set -euo pipefail
set_name=$1
out=results/scale_${set_name}.jsonl
: > "$out"

run() {
    local nt=$1
    shift
    local line
    if line=$(OMP_NUM_THREADS=$nt XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        python -u scripts/bench_scaling.py "$@" | grep '^JSON_RESULT:'); then
        echo "${line#JSON_RESULT:}" >> "$out"
    else
        echo "{\"status\":\"failed\",\"nthreads\":$nt,\"args\":\"$*\"}" >> "$out"
    fi
}

raw_ops="hp_alm2map_s0 hp_alm2map_s2 hp_map2alm_s0_pix3 hp_map2alm_s0_ring3 hp_map2alm_s0_unif3 hp_map2alm_s0_unif0 hp_map2alm_s2
ducc_syn_s0 ducc_syn_s2 ducc_adj_s0 ducc_adj_s2 jax_alm2map_s0 jax_alm2map_s2 jax_adj_s0 jax_adj_s2 jax_map2alm_s0_unif3 jax_map2alm_s2_unif3"

case $set_name in
    base)
        for ns in 1024 2048 4096; do
            lmax=$((2 * ns)); nruns=$([ "$ns" -eq 4096 ] && echo 2 || echo 3)
            for nt in 8 32 64; do
                for op in $raw_ops; do run "$nt" raw --op "$op" --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nruns "$nruns"; done
                for code in glass narcissus; do
                    run "$nt" stages --code "$code" --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns "$nruns"
                done
            done
        done
        for ns in 1024 2048 4096; do
            lmax=$((2 * ns))
            for s in 5 20 50; do
                for mode in ckpt_stream_f64 ckpt_stream_f32; do
                    run 64 grad --mode "$mode" --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 1
                done
            done
            run 64 grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells 5 --nthreads 64 --nruns 1
        done
        ;;
    8192)
        for lmax in 8192 16384; do
            for nt in 8 32 64; do
                for op in $raw_ops; do run "$nt" raw --op "$op" --nside 8192 --lmax "$lmax" --nthreads "$nt" --nruns 1; done
                for code in glass narcissus; do
                    run "$nt" stages --code "$code" --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1 --skip-solve
                done
            done
            for s in 5 20 50; do
                for mode in ckpt_stream_f64 ckpt_stream_f32; do
                    run 64 grad --mode "$mode" --nside 8192 --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 1
                done
            done
        done
        ;;
esac
