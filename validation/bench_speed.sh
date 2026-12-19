#!/bin/bash
# Head-to-head speed sweep of narcissus against GLASS, one fresh process per case.
# Usage (from the repository root, inside validation/slurm/run.sh): bash validation/bench_speed.sh {main|1024|2048|4096|4core|field_1024|field_2048|field_4096|field_threads|field_glass_jax}
# `main` writes validation/results/bench_main_{4core,32core,stream_4096}.jsonl (the speed page's head-to-head);
# the other sets write validation/results/bench_speed_<set>.jsonl. The `field_*` sets run every lightcone code
# (GLASS, a healpy pipeline, FLASK at $FLASK_BIN, narcissus) and write
# validation/results/landscape/engine_<set>.jsonl.
set -euo pipefail
set_name=$1
out=validation/results/bench_speed_${set_name}.jsonl

first_cores() {  # the first $1 cores this job may use, as a taskset list
    python3 -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0))[:$1])))"
}

run() {  # pinned to the first $nt cores, so XLA's thread pool matches the thread count too
    local tag=$1 nt=$2
    shift 2
    OMP_NUM_THREADS=$nt XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        taskset -c "$(first_cores "$nt")" python validation/bench_speed.py --nthreads "$nt" "$@" | grep '^{' | tail -n 1 \
        | python -c "import sys, json; d = json.loads(sys.stdin.read()); d['tag'] = '$tag'; print(json.dumps(d))" \
        | tee -a "$out" || echo "case $tag failed" >&2
}

modes="hpx_pix1_f64 gl_to_hpx_f64 gl_to_alm_f64 gl_to_hpx_f32 gl_to_alm_f32"
field_modes="gl_to_hpx_f64 gl_to_hpx_f32 gl_to_alm_f32 stream_to_hpx_f64 stream_to_hpx_f32 stream_to_alm_f32 gl_to_hpx_allplanes_f64"

field() {  # every code at one nside and thread count
    local ns=$1 nt=$2 nruns=$3
    run "glass_${ns}_${nt}" "$nt" --code glass --nside "$ns" --nruns "$nruns" --skip-solve
    run "healpy_${ns}_${nt}" "$nt" --code healpy --nside "$ns" --nruns "$nruns"
    run "flask_${ns}_${nt}" "$nt" --code flask --nside "$ns" --nruns "$nruns"
    run "gl_to_hpx_f64_jaxnormal_${ns}_${nt}" "$nt" --code narcissus --mode gl_to_hpx_f64 --latents jax_normal \
        --nside "$ns" --nruns "$nruns" --skip-solve --no-grad
    for m in $field_modes; do
        run "${m}_${ns}_${nt}" "$nt" --code narcissus --mode "$m" --nside "$ns" --nruns "$nruns" --skip-solve --no-grad
    done
}
case $set_name in
    main)
        out=validation/results/bench_main_4core.jsonl; : > "$out"
        for ns in 256 1024; do
            run "glass_${ns}_4c" 4 --code glass --nside "$ns" --nruns 5
            run "hpx_pix1_f64_${ns}_4c" 4 --code narcissus --mode hpx_pix1_f64 --nside "$ns" --nruns 5
            run "gl_to_hpx_f64_${ns}_4c" 4 --code narcissus --mode gl_to_hpx_f64 --nside "$ns" --nruns 5
            for m in gl_to_alm_f64 gl_to_hpx_f32; do
                run "${m}_${ns}_4c" 4 --code narcissus --mode "$m" --nside "$ns" --nruns 5 --skip-solve
            done
        done
        out=validation/results/bench_main_32core.jsonl; : > "$out"
        for ns in 1024 2048; do
            nruns=$([ "$ns" -eq 1024 ] && echo 5 || echo 3)
            run "glass_${ns}_32c" 32 --code glass --nside "$ns" --nruns "$nruns" --skip-solve
            for m in $modes; do
                run "${m}_${ns}_32c" 32 --code narcissus --mode "$m" --nside "$ns" --nruns "$nruns" --skip-solve
            done
        done
        out=validation/results/bench_main_stream_4096.jsonl; : > "$out"
        for cfg in "GL float64" "GL float32" "healpix float64"; do
            read -r grid dtype <<< "$cfg"
            OMP_NUM_THREADS=32 XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=32" \
                python validation/bench_stream_4096.py --nside 4096 --lmax 8192 --nshells 20 --ncorr 3 \
                --grid "$grid" --dtype "$dtype" --nthreads 32 | tail -n 1 | tee -a "$out"
        done
        ;;
    1024|2048|4096)
        : > "$out"
        ns=$set_name
        nruns=$([ "$ns" -eq 1024 ] && echo 5 || ([ "$ns" -eq 2048 ] && echo 3 || echo 2))
        for nt in 8 32; do
            run "glass_$ns" "$nt" --code glass --nside "$ns" --nruns "$nruns" --skip-solve
            for m in $modes; do
                run "${m}_$ns" "$nt" --code narcissus --mode "$m" --nside "$ns" --nruns "$nruns" --skip-solve --stages
            done
            if [ "$ns" -eq 1024 ]; then
                run "gl125_to_hpx_f64_$ns" "$nt" --code narcissus --mode gl125_to_hpx_f64 --nside "$ns" --nruns "$nruns" --skip-solve
            fi
        done
        ;;
    field_1024|field_2048|field_4096)
        ns=${set_name#field_}
        out=validation/results/landscape/engine_${set_name}.jsonl; mkdir -p validation/results/landscape; : > "$out"
        nruns=$([ "$ns" -eq 4096 ] && echo 2 || echo 3)
        field "$ns" 32 "$nruns"
        ;;
    field_threads)
        out=validation/results/landscape/engine_field_threads.jsonl; mkdir -p validation/results/landscape; : > "$out"
        for nt in 8 32 64; do
            field 2048 "$nt" 3
        done
        ;;
    field_glass_jax)  # GLASS with JAX arrays; one realisation at nside 2048 takes about 17 minutes
        out=validation/results/landscape/engine_field_glass_jax.jsonl; mkdir -p validation/results/landscape; : > "$out"
        run glass_jax_1024_32 32 --code glass_jax --nside 1024 --nruns 3 --skip-solve
        run glass_jax_2048_32 32 --code glass_jax --nside 2048 --nruns 1 --skip-solve
        ;;
    4core)
        : > "$out"
        for ns in 256 1024; do
            run "glass_${ns}_4c" 4 --code glass --nside "$ns" --nruns 5
            for m in hpx_pix1_f64 gl_to_hpx_f64 gl_to_alm_f64 gl_to_hpx_f32; do
                run "${m}_${ns}_4c" 4 --code narcissus --mode "$m" --nside "$ns" --nruns 5
            done
        done
        ;;
esac
