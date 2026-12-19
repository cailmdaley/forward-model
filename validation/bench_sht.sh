#!/bin/bash
# Spherical harmonic transform sweep across backends, one fresh process per case.
# Usage (from the repository root, inside validation/slurm/run.sh): bash validation/bench_sht.sh {cpu|threads|gpu}
# COMPETITORS names the directories holding the competitor packages (s2fft, jax_healpy, shtns,
# torch_harmonics), prepended to PYTHONPATH; for `gpu`, SHTns must be the CUDA build.
# Rows go to validation/results/landscape/sht_<set>.jsonl.
set -uo pipefail
set_name=$1
mkdir -p validation/results/landscape
out=validation/results/landscape/sht_${set_name}.jsonl
: > "$out"
export PYTHONPATH="${COMPETITORS:+$COMPETITORS:}$PYTHONPATH"
nt_alloc=${SLURM_CPUS_PER_TASK:-1}

first_cores() {  # the first $1 cores this job may use, as a taskset list
    python3 -c "import os; print(','.join(map(str, sorted(os.sched_getaffinity(0))[:$1])))"
}

run() {  # run <threads> <bench_sht.py arguments>, pinned to the first <threads> cores of the allocation
    local nt=$1
    shift
    OMP_NUM_THREADS=$nt XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt" \
        timeout "${CASE_TIMEOUT:-1800}" taskset -c "$(first_cores "$nt")" python validation/bench_sht.py --nthreads "$nt" "$@" \
        2> >(tail -n 3 >&2) | grep '^{' | tail -n 1 | tee -a "$out"
}

case $set_name in
    cpu)
        for lmax in 2048 4096 8192; do
            for spin in 0 2; do
                for b in ducc0 narcissus healpy jax_healpy; do
                    run "$nt_alloc" --backend $b --grid healpix --lmax $lmax --spin $spin --nruns 3
                done
                for b in ducc0 narcissus; do
                    run "$nt_alloc" --backend $b --grid gl --lmax $lmax --spin $spin --nruns 3
                done
            done
            for spin in 0 1; do
                run "$nt_alloc" --backend shtns --grid gl --lmax $lmax --spin $spin --nruns 3
                run "$nt_alloc" --backend ducc0 --grid gl --lmax $lmax --spin $spin --nruns 3
            done
        done
        for lmax in 512 1024 2048; do
            run "$nt_alloc" --backend s2fft --grid healpix --lmax $lmax --spin 0 --nruns 2
            run "$nt_alloc" --backend s2fft --grid gl --lmax $lmax --spin 0 --nruns 2
            run "$nt_alloc" --backend s2fft --grid healpix --lmax $lmax --spin 2 --nruns 2
        done
        # torch-harmonics stores the Legendre tensors, (lmax + 1)^3 values per direction.
        for lmax in 256 512 1024; do
            run "$nt_alloc" --backend torch_harmonics --grid gl --lmax $lmax --spin 0 --nruns 2
        done
        ;;
    threads)
        for nt in 8 16 32 64; do
            for lmax in 4096 8192; do
                run "$nt" --backend ducc0 --grid gl --lmax $lmax --spin 0 --nruns 3
                run "$nt" --backend shtns --grid gl --lmax $lmax --spin 0 --nruns 3
                run "$nt" --backend ducc0 --grid healpix --lmax $lmax --spin 2 --nruns 3
                run "$nt" --backend healpy --grid healpix --lmax $lmax --spin 2 --nruns 3
            done
        done
        ;;
    gpu)
        for lmax in 512 1024 2048 4096 8192; do
            for grid in healpix gl; do
                run "$nt_alloc" --backend s2fft --grid $grid --lmax $lmax --spin 0 --nruns 3
                run "$nt_alloc" --backend s2fft_cuda --grid $grid --lmax $lmax --spin 0 --nruns 3
                run "$nt_alloc" --backend s2fft --grid $grid --lmax $lmax --spin 2 --nruns 3
            done
            run "$nt_alloc" --backend shtns --grid gl --lmax $lmax --spin 0 --gpu --nruns 3
            run "$nt_alloc" --backend shtns --grid gl --lmax $lmax --spin 1 --gpu --nruns 3
            run "$nt_alloc" --backend torch_harmonics --grid gl --lmax $lmax --spin 0 --gpu --nruns 3
        done
        ;;
esac
