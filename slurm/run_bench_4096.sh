#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fm-speed-4096
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --time=00:45:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-speed/logs/b4096_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-speed/logs/b4096_%j.err

set -euo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-speed
SPEED_VENV=$WORKDIR/.venv
cd "$WORKDIR"
mkdir -p logs results

module load python/3.12.4
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HEALPY_DATAPATH=$WORKDIR/.healpy_data
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/matplotlib
mkdir -p "$MPLCONFIGDIR"

echo "Node: $(hostname)"
lscpu | grep -E "Model name|Socket|Core" | head -n 4 || true

OUT=$WORKDIR/results/bench_4096.jsonl
rm -f "$OUT"

run_one() {
    local tag=$1
    local nt=$2
    shift 2
    export OMP_NUM_THREADS=$nt
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt"
    echo "[$(date +%H:%M:%S)] tag=$tag nt=$nt args=$*"
    "$SPEED_VENV/bin/python" benchmarks/bench_speed.py --nthreads "$nt" "$@" \
        | tail -n 1 \
        | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); d['tag']='$tag'; print(json.dumps(d))" \
        | tee -a "$OUT"
}

echo "=== Head-to-head at nside=4096 (lmax=8192, 5 shells, nt=8 and 32) ==="
for nt in 8 32; do
    run_one "glass_4096"         "$nt" --code glass --nside 4096 --nruns 2 --skip-solve
    run_one "hpx_unif3_f64_4096" "$nt" --code narcissus --mode hpx_unif3_f64 --nside 4096 --nruns 2 --skip-solve
    run_one "hpx_pix1_f64_4096"  "$nt" --code narcissus --mode hpx_pix1_f64 --nside 4096 --nruns 2 --skip-solve
    run_one "gl_to_hpx_f64_4096" "$nt" --code narcissus --mode gl_to_hpx_f64 --nside 4096 --nruns 2 --stages
    run_one "gl_to_alm_f64_4096" "$nt" --code narcissus --mode gl_to_alm_f64 --nside 4096 --nruns 2 --skip-solve --stages
    run_one "gl_to_hpx_f32_4096" "$nt" --code narcissus --mode gl_to_hpx_f32 --nside 4096 --nruns 2 --skip-solve --stages
    run_one "gl_to_alm_f32_4096" "$nt" --code narcissus --mode gl_to_alm_f32 --nside 4096 --nruns 2 --skip-solve --stages
done

echo "=== DONE ==="
