#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fm-speed-prog
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-speed/logs/prog_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-speed/logs/prog_%j.err

set -euo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-speed
MAIN_VENV=/project/def-waerbeke/cdaley/forward-model/.venv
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

OUT_PROG=$WORKDIR/results/bench_progression.jsonl
OUT_4C=$WORKDIR/results/bench_4core.jsonl
rm -f "$OUT_PROG" "$OUT_4C"

run_one() {
    local outfile=$1
    local tag=$2
    local venv=$3
    local py_extra=$4
    local nt=$5
    shift 5
    export OMP_NUM_THREADS=$nt
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt"
    echo "[$(date +%H:%M:%S)] tag=$tag nt=$nt args=$*"
    PYTHONPATH="$py_extra" "$venv/bin/python" benchmarks/bench_speed.py --nthreads "$nt" "$@" \
        | tail -n 1 \
        | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); d['tag']='$tag'; print(json.dumps(d))" \
        | tee -a "$outfile"
}

echo "=== PART 1: Step-by-step progression at nside=1024 (nt=8 and 32, same node) ==="
for nt in 8 32; do
    run_one "$OUT_PROG" "glass_1024"            "$SPEED_VENV" ""            "$nt" --code glass --nside 1024 --nruns 5
    run_one "$OUT_PROG" "step0_ducc41_hpx_u3"   "$MAIN_VENV"  "$WORKDIR/src" "$nt" --code narcissus --mode hpx_unif3_f64 --nside 1024 --nruns 5
    run_one "$OUT_PROG" "step1_ducc42_hpx_u3"   "$SPEED_VENV" ""            "$nt" --code narcissus --mode hpx_unif3_f64 --nside 1024 --nruns 5
    run_one "$OUT_PROG" "step2a_hpx_pix1_f64"   "$SPEED_VENV" ""            "$nt" --code narcissus --mode hpx_pix1_f64 --nside 1024 --nruns 5 --skip-solve --stages
    run_one "$OUT_PROG" "step2b_hpx_pix0_f64"   "$SPEED_VENV" ""            "$nt" --code narcissus --mode hpx_pix0_f64 --nside 1024 --nruns 5 --skip-solve
    run_one "$OUT_PROG" "step3a_gl_to_hpx_f64"  "$SPEED_VENV" ""            "$nt" --code narcissus --mode gl_to_hpx_f64 --nside 1024 --nruns 5 --skip-solve --stages
    run_one "$OUT_PROG" "step3b_gl_to_alm_f64"  "$SPEED_VENV" ""            "$nt" --code narcissus --mode gl_to_alm_f64 --nside 1024 --nruns 5 --skip-solve --stages
    run_one "$OUT_PROG" "step3c_gl125_hpx_f64"  "$SPEED_VENV" ""            "$nt" --code narcissus --mode gl125_to_hpx_f64 --nside 1024 --nruns 5 --skip-solve
    run_one "$OUT_PROG" "step4a_gl_to_hpx_f32"  "$SPEED_VENV" ""            "$nt" --code narcissus --mode gl_to_hpx_f32 --nside 1024 --nruns 5 --skip-solve --stages
    run_one "$OUT_PROG" "step4b_gl_to_alm_f32"  "$SPEED_VENV" ""            "$nt" --code narcissus --mode gl_to_alm_f32 --nside 1024 --nruns 5 --skip-solve --stages
    run_one "$OUT_PROG" "step4c_hpx_pix1_f32"   "$SPEED_VENV" ""            "$nt" --code narcissus --mode hpx_pix1_f32 --nside 1024 --nruns 5 --skip-solve
done

echo "=== PART 2: Head-to-head at nside=2048 (nt=8 and 32, same node) ==="
for nt in 8 32; do
    run_one "$OUT_PROG" "glass_2048"            "$SPEED_VENV" "" "$nt" --code glass --nside 2048 --nruns 3 --skip-solve
    run_one "$OUT_PROG" "hpx_unif3_f64_2048"    "$SPEED_VENV" "" "$nt" --code narcissus --mode hpx_unif3_f64 --nside 2048 --nruns 3 --skip-solve
    run_one "$OUT_PROG" "hpx_pix1_f64_2048"     "$SPEED_VENV" "" "$nt" --code narcissus --mode hpx_pix1_f64 --nside 2048 --nruns 3 --skip-solve
    run_one "$OUT_PROG" "gl_to_hpx_f64_2048"    "$SPEED_VENV" "" "$nt" --code narcissus --mode gl_to_hpx_f64 --nside 2048 --nruns 3 --stages
    run_one "$OUT_PROG" "gl_to_alm_f64_2048"    "$SPEED_VENV" "" "$nt" --code narcissus --mode gl_to_alm_f64 --nside 2048 --nruns 3 --skip-solve --stages
    run_one "$OUT_PROG" "gl_to_hpx_f32_2048"    "$SPEED_VENV" "" "$nt" --code narcissus --mode gl_to_hpx_f32 --nside 2048 --nruns 3 --skip-solve --stages
    run_one "$OUT_PROG" "gl_to_alm_f32_2048"    "$SPEED_VENV" "" "$nt" --code narcissus --mode gl_to_alm_f32 --nside 2048 --nruns 3 --skip-solve --stages
done

echo "=== PART 3: 4-core VALIDATION.md apples-to-apples refresh (nside=256 and 1024) ==="
for ns in 256 1024; do
    run_one "$OUT_4C" "glass_${ns}_4c"          "$SPEED_VENV" "" 4 --code glass --nside "$ns" --nruns 5
    run_one "$OUT_4C" "hpx_pix1_f64_${ns}_4c"   "$SPEED_VENV" "" 4 --code narcissus --mode hpx_pix1_f64 --nside "$ns" --nruns 5
    run_one "$OUT_4C" "gl_to_hpx_f64_${ns}_4c"  "$SPEED_VENV" "" 4 --code narcissus --mode gl_to_hpx_f64 --nside "$ns" --nruns 5
    run_one "$OUT_4C" "gl_to_alm_f64_${ns}_4c"  "$SPEED_VENV" "" 4 --code narcissus --mode gl_to_alm_f64 --nside "$ns" --nruns 5 --skip-solve
    run_one "$OUT_4C" "gl_to_hpx_f32_${ns}_4c"  "$SPEED_VENV" "" 4 --code narcissus --mode gl_to_hpx_f32 --nside "$ns" --nruns 5 --skip-solve
done

echo "=== DONE ==="
