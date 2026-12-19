#!/bin/bash
# Head-to-head lensing benchmark: every code on the same shells, one fresh process per case.
# Usage (from the repository root, inside validation/slurm/run.sh with 32 CPUs and 96G):
#   PKGS=/path/to/competitor/packages bash validation/bench_raytrace.sh
# PKGS holds pkgs/ (BornRaytrace, UFalcon), pkgs_dorian_mpi/ (Dorian) and pkgs_jaxfli/ (jax-fli and
# its git-pinned JaxPM and jax-cosmo), installed with `pip install --no-deps --target`.
# Writes $RAYTRACE_WORK/bench/*.json and *.npy, then validation/results/landscape/raytrace.json.
set -euo pipefail
base=$PYTHONPATH
run() { PYTHONPATH="$2:$base" python -u validation/bench_raytrace.py --code "$1" --nside "$3" --zs 16 | tail -n 3; }

for code in narcissus_born narcissus_born_quad narcissus_rt; do run $code "" 2048; done
for nside in 512 1024; do
    for code in narcissus_rt narcissus_born_grad narcissus_rt_grad; do run $code "" $nside; done
done
for code in glass_born bornraytrace ufalcon; do run $code "$PKGS/pkgs" 2048; done
for code in jaxfli_born_midpoint jaxfli_born_gl; do run $code "$PKGS/pkgs_jaxfli" 2048; done
for code in dorian_nufft dorian_bilinear; do run $code "$PKGS/pkgs_dorian_mpi" 2048; done
python validation/bench_raytrace.py --summarise --nside 2048 --zs 16
