#!/bin/bash
# Runs every code of bench_spectra.py in its own process (clean peak-memory readings).
# Submit from the repository root with the competitor codes on PYTHONPATH, e.g.
#   sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=2:00:00 \
#       --export=ALL,N5K_DIR=<N5K clone>,PYTHONPATH=<pyccl, pylevin, classy, jax_cosmo>,MODULES="StdEnv/2023 gcc/12.3 python/3.12.4 arrow gsl/2.7 fftw/3.3.10" \
#       validation/slurm/run.sh bash validation/bench_spectra.sh [codes...]
set -euo pipefail
codes=("${@:-narcissus narcissus-limber ccl-limber ccl-fkem jax-cosmo pylevin camb-sources class-sources narcissus-sources}")
for code in ${codes[@]}; do
    echo "=== $code"
    python validation/bench_spectra.py --code "$code" || echo "$code failed"
done
