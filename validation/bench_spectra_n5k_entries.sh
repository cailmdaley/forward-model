#!/bin/bash
# Runs the N5K challenge entries with their authors' configurations, one process each, in sequence.
# Builds nothing: N5K_ENTRIES is an N5K copy with libfftlogx built, and levinpower and matterlib are on PYTHONPATH.
# Submit from the repository root on one core, e.g.
#   sbatch --account=<account> --cpus-per-task=1 --mem=16G --time=2:00:00 \
#       --export=ALL,N5K_DIR=<N5K clone>,N5K_ENTRIES=<built N5K copy>,LEVINPOWER_SRC=<nonLimber clone>,PYTHONPATH=<pyccl, levinpower, matterlib>,MODULES="StdEnv/2023 gcc/12.3 python/3.12.4 arrow gsl/2.7 fftw/3.3.10" \
#       validation/slurm/run.sh bash validation/bench_spectra_n5k_entries.sh
set -uo pipefail
run() { echo "=== $*"; python validation/bench_spectra_n5k_entries.py "$@" || echo "failed: $*"; }
# fiducial configurations (N5K's run_timer.sh)
run --entry FKEM --config confs/config_fkem.yml --label fiducial
run --entry Levin --config confs/config_levin.yml --label fiducial
run --entry MATTER --config confs/config_matter.yml --label fiducial
# Levin with its splines precomputed (N5K's tests/config_levin_precompute.yml)
run --entry Levin --config tests/config_levin_precompute.yml --label precompute_splines
# the fastest configurations the authors sent for Delta chi^2 targets 0.2, 0.7, 1.2, 1.7 at ell < 200 (N5K's confs/deltachi2;
# FKEM sent none, Levin's 0.2 configuration is its fiducial one)
for t in 0p7 1p2 1p7; do run --entry Levin --config confs/deltachi2/config_levin_fast_delta_chi2_$t.yml --label "target ${t/p/.}"; done
for t in 02 07 12 17; do run --entry MATTER --config confs/deltachi2/config_matter_chi$t.yml --label "target ${t:0:1}.${t:1}"; done
