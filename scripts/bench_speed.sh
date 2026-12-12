#!/bin/bash
# Head-to-head speed sweep of narcissus against GLASS, one fresh process per case.
# Usage (from the repository root, inside slurm/run.sh): bash scripts/bench_speed.sh {1024|2048|4096|4core}
# Appends one JSON line per case to results/bench_speed_<set>.jsonl.
set -euo pipefail
set_name=$1
out=results/bench_speed_${set_name}.jsonl
: > "$out"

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
    1024|2048|4096)
        ns=$set_name
        nruns=$([ "$ns" -eq 1024 ] && echo 5 || ([ "$ns" -eq 2048 ] && echo 3 || echo 2))
        for nt in 8 32; do
            run "glass_$ns" "$nt" --code glass --nside "$ns" --nruns "$nruns" --skip-solve
            for m in $modes; do
                run "${m}_$ns" "$nt" --code narcissus --mode "$m" --nside "$ns" --nruns "$nruns" --skip-solve --stages
            done
        done
        ;;
    4core)
        for ns in 256 1024; do
            run "glass_${ns}_4c" 4 --code glass --nside "$ns" --nruns 5
            for m in hpx_pix1_f64 gl_to_hpx_f64 gl_to_alm_f64 gl_to_hpx_f32; do
                run "${m}_${ns}_4c" 4 --code narcissus --mode "$m" --nside "$ns" --nruns 5
            done
        done
        ;;
esac
