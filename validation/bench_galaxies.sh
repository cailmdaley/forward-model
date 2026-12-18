#!/bin/bash
# Galaxy-sampling landscape benchmark on one whole Narval CPU node (64 cores) or one A100.
# Appends one JSON line per run to validation/results/bench_galaxies.jsonl.
#   sbatch --account=<account>_cpu --exclusive --mem=0 --time=06:00:00 validation/slurm/run.sh bash validation/bench_galaxies.sh cpu
#   sbatch --account=<account>_gpu --gpus=a100:1 --cpus-per-task=8 --mem=120G --time=01:00:00 \
#          --export=ALL,VENV=<gpu venv>,MODULES="python/3.12.4 cuda/12.6" validation/slurm/run.sh bash validation/bench_galaxies.sh gpu
# FLASK and CoLoRe need FLASK_BIN, COLORE_BIN, GALAXIES_BENCH_DIR and their runtime libraries
# (module load gsl fftw cfitsio healpix/3.83, plus libconfig for CoLoRe on LD_LIBRARY_PATH).
set -u
out=validation/results/bench_galaxies.jsonl
hw_cpu="Narval CPU node, 2x AMD EPYC 7532 (64 cores)"
hw_gpu="Narval GPU node, NVIDIA A100-40GB"
run() {
  local hw=$1; shift
  python validation/bench_galaxies.py "$@" | python -c "import json,sys; [print(json.dumps(dict(json.loads(l), hardware='$hw'))) for l in sys.stdin if l.startswith('{')]" >> $out
}
if [ "$1" = cpu ]; then
  for cfg in "1024 1e7" "2048 1e8" "4096 1e8" "4096 1e9" "8192 1e9"; do
    set -- $cfg
    for t in 64 32 8; do run "$hw_cpu" --code narcissus --nside $1 --ngal-total $2 --nthreads $t --repeat 1; done
    run "$hw_cpu" --code narcissus --nside $1 --ngal-total $2 --nthreads 1 --repeat 1
    run "$hw_cpu" --code glass --nside $1 --ngal-total $2 --nthreads 1 --repeat 1
    [ $1 -le 4096 ] && run "$hw_cpu" --code narcissus-exact --nside $1 --ngal-total $2 --nthreads 64 --repeat 1
  done
  for cfg in "1024 1e7" "2048 1e8" "4096 1e8"; do
    set -- $cfg
    run "$hw_cpu" --code flask --nside $1 --ngal-total $2 --nthreads 64
  done
  for cfg in "512 1e7" "1024 1e8" "2048 1e8" "2048 1e9"; do
    set -- $cfg
    run "$hw_cpu" --code colore --nside 0 --colore-ngrid $1 --ngal-total $2 --nthreads 64
  done
else
  for cfg in "1024 1e7" "2048 1e8" "4096 1e8" "4096 1e9" "8192 1e9"; do
    set -- $cfg
    run "$hw_gpu" --code narcissus-gpu --nside $1 --ngal-total $2 --repeat 2
  done
fi
