#!/bin/bash
# Head-to-head speed sweep of narcissus against GLASS, one fresh process per case.
# Usage (from the repository root, inside slurm/run.sh): bash scripts/bench_speed.sh {main|1024|2048|4096|4core}
# `main` writes results/bench_main_{4core,32core,stream_4096}.jsonl (the speed page's head-to-head);
# the other sets write results/bench_speed_<set>.jsonl.
set -euo pipefail
set_name=$1
out=results/bench_speed_${set_name}.jsonl

run() {
    local tag=$1 nt=$2
    shift 2
    OMP_NUM_THREADS=$nt XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        python scripts/bench_speed.py --nthreads "$nt" "$@" | tail -n 1 \
        | python -c "import sys, json; d = json.loads(sys.stdin.read()); d['tag'] = '$tag'; print(json.dumps(d))" \
        | tee -a "$out"
}

modes="hpx_pix1_f64 gl_to_hpx_f64 gl_to_alm_f64 gl_to_hpx_f32 gl_to_alm_f32"
case $set_name in
    main)
        out=results/bench_main_4core.jsonl; : > "$out"
        for ns in 256 1024; do
            run "glass_${ns}_4c" 4 --code glass --nside "$ns" --nruns 5
            run "hpx_pix1_f64_${ns}_4c" 4 --code narcissus --mode hpx_pix1_f64 --nside "$ns" --nruns 5
            run "gl_to_hpx_f64_${ns}_4c" 4 --code narcissus --mode gl_to_hpx_f64 --nside "$ns" --nruns 5
            for m in gl_to_alm_f64 gl_to_hpx_f32; do
                run "${m}_${ns}_4c" 4 --code narcissus --mode "$m" --nside "$ns" --nruns 5 --skip-solve
            done
        done
        out=results/bench_main_32core.jsonl; : > "$out"
        for ns in 1024 2048; do
            nruns=$([ "$ns" -eq 1024 ] && echo 5 || echo 3)
            run "glass_${ns}_32c" 32 --code glass --nside "$ns" --nruns "$nruns" --skip-solve
            for m in $modes; do
                run "${m}_${ns}_32c" 32 --code narcissus --mode "$m" --nside "$ns" --nruns "$nruns" --skip-solve
            done
        done
        out=results/bench_main_stream_4096.jsonl; : > "$out"
        for cfg in "GL float64" "GL float32" "healpix float64"; do
            read -r grid dtype <<< "$cfg"
            OMP_NUM_THREADS=32 XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=32" \
                python scripts/bench_stream_4096.py --nside 4096 --lmax 8192 --nshells 20 --ncorr 3 \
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
