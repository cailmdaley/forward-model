#!/bin/bash
# Scaling sweep (isolated transforms, per-stage realisation, forward and reverse mode) up to nside 8192.
# Usage (from the repository root, inside validation/slurm/run.sh): bash validation/bench_scaling.sh {base|8192|8192_stages|8192_grad}
# Appends one JSON line per case to validation/results/scale_<set>.jsonl; plot with validation/plot_scaling.py.
set -euo pipefail
set_name=$1
out=validation/results/scale_${set_name}.jsonl
: > "$out"

run() {
    local nt=$1
    shift
    local line
    if line=$(OMP_NUM_THREADS=$nt XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        python -u validation/bench_scaling.py "$@" | grep '^JSON_RESULT:'); then
        echo "${line#JSON_RESULT:}" >> "$out"
    else
        echo "{\"status\":\"failed\",\"nthreads\":$nt,\"args\":\"$*\"}" >> "$out"
    fi
}

raw_ops="hp_alm2map_s0 hp_alm2map_s2 hp_map2alm_s0_pix3 hp_map2alm_s0_ring3 hp_map2alm_s0_unif3 hp_map2alm_s0_unif0 hp_map2alm_s2
ducc_syn_s0 ducc_syn_s2 ducc_adj_s0 ducc_adj_s2 jax_alm2map_s0 jax_alm2map_s2 jax_adj_s0 jax_adj_s2 jax_map2alm_s0_unif3 jax_map2alm_s2_unif3"

run_8192_stages() {
    for lmax in 8192 16384; do
        for nt in 8 32 64; do
            for op in $raw_ops; do run "$nt" raw --op "$op" --nside 8192 --lmax "$lmax" --nthreads "$nt" --nruns 1; done
            run "$nt" stages --code glass --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1 --skip-solve
            if [ "$nt" -eq 64 ] && [ "$lmax" -eq 16384 ]; then
                run "$nt" stages --code narcissus --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1
            else
                run "$nt" stages --code narcissus --nside 8192 --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns 1 --skip-solve
            fi
        done
    done
}

run_8192_grad() {
    run 64 grad --mode ckpt_stream_f64 --nside 4096 --lmax 8192 --nshells 50 --nthreads 64 --nruns 1
    run 64 grad --mode standard_f64 --nside 8192 --lmax 16384 --nshells 5 --nthreads 64 --nruns 1
    for s in 5 20 50; do
        for mode in ckpt_stream_f64 ckpt_stream_f32; do
            run 64 grad --mode "$mode" --nside 8192 --lmax 16384 --nshells "$s" --nthreads 64 --nruns 1
        done
    done
}

case $set_name in
    base)
        for ns in 1024 2048 4096; do
            lmax=$((2 * ns)); nruns=$([ "$ns" -eq 4096 ] && echo 2 || echo 3)
            for nt in 8 32 64; do
                for op in $raw_ops; do run "$nt" raw --op "$op" --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nruns "$nruns"; done
                for code in glass narcissus; do
                    skip=""
                    if [ "$nt" -ne 64 ] || { [ "$code" = "glass" ] && [ "$ns" -gt 1024 ]; }; then
                        skip="--skip-solve"
                    fi
                    run "$nt" stages --code "$code" --nside "$ns" --lmax "$lmax" --nthreads "$nt" --nshells 5 --ncorr 3 --nruns "$nruns" $skip
                done
            done
        done
        for ns in 1024 2048 4096; do
            lmax=$((2 * ns))
            for s in 5 20 50; do
                for mode in ckpt_stream_f64 ckpt_stream_f32; do
                    if [ "$ns" -eq 4096 ] && [ "$s" -eq 50 ] && [ "$mode" = "ckpt_stream_f64" ]; then
                        continue
                    fi
                    run 64 grad --mode "$mode" --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 1
                done
            done
            for s in 5 20; do
                run 64 grad --mode standard_f64 --nside "$ns" --lmax "$lmax" --nshells "$s" --nthreads 64 --nruns 1
            done
        done
        ;;
    8192)
        run_8192_stages
        run_8192_grad
        ;;
    8192_stages)
        run_8192_stages
        ;;
    8192_grad)
        run_8192_grad
        ;;
esac
