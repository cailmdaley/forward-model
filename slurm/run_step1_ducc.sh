#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fm-speed-step1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:25:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-speed/logs/step1_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-speed/logs/step1_%j.err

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
lscpu | grep -E "Model name|Flags|Socket|Core" | head -n 5 || true

echo "=== 1. Build ducc0 0.42.0 natively (-march=native + LTO) ==="
source "$SPEED_VENV/bin/activate"
export CMAKE_BUILD_PARALLEL_LEVEL=32
export DUCC0_OPTIMIZATION=native-strip
BUILD_TMP=${SLURM_TMPDIR:-/tmp}/ducc0_build
rm -rf "$BUILD_TMP" && mkdir -p "$BUILD_TMP"
t0=$(date +%s)
pip wheel --no-deps --no-build-isolation --wheel-dir "$BUILD_TMP" "$WORKDIR/.wheelcache/ducc0-0.42.0.tar.gz"
t1=$(date +%s)
echo "ducc0 0.42.0 native build took $((t1 - t0)) s"
ls -lh "$BUILD_TMP"
cp "$BUILD_TMP"/ducc0-*.whl "$WORKDIR/.wheelcache/"
pip install --no-deps --force-reinstall "$BUILD_TMP"/ducc0-*.whl
python -c "import ducc0; print('Installed ducc0:', ducc0.__version__, ducc0.__file__)"
deactivate

OUT_JSONL=$WORKDIR/results/step1_ducc_compare.jsonl
rm -f "$OUT_JSONL"

run_suite() {
    local label=$1
    local venv=$2
    local py_extra=$3
    for nt in 8 32; do
        export OMP_NUM_THREADS=$nt
        export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt"
        echo "--- $label | raw nside=1024 nt=$nt ---"
        PYTHONPATH="$py_extra" "$venv/bin/python" benchmarks/bench_step1_ducc.py --nside 1024 --lmax 2048 --nthreads "$nt" --nrep 5 \
            | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); d['label']='$label'; d['kind']='raw'; print(json.dumps(d))" | tee -a "$OUT_JSONL"
        echo "--- $label | raw nside=2048 nt=$nt ---"
        PYTHONPATH="$py_extra" "$venv/bin/python" benchmarks/bench_step1_ducc.py --nside 2048 --lmax 4096 --nthreads "$nt" --nrep 3 \
            | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); d['label']='$label'; d['kind']='raw'; print(json.dumps(d))" | tee -a "$OUT_JSONL"
        echo "--- $label | bench_single nside=1024 nt=$nt ---"
        PYTHONPATH="$py_extra" "$venv/bin/python" benchmarks/bench_single.py --code narcissus --inputs results/bench_inputs_nside1024.npz --nside 1024 --lmax 2048 --nruns 5 --nthreads "$nt" \
            | tail -n 1 | python3 -c "import sys,json; d=json.loads(sys.stdin.read()); d['label']='$label'; d['kind']='pipeline'; d['nthreads']=$nt; print(json.dumps(d))" | tee -a "$OUT_JSONL"
    done
}

echo "=== 2. Benchmark ducc0 0.41.0+computecanada (baseline) ==="
run_suite "ducc0_0.41_cc" "$MAIN_VENV" "$WORKDIR/src"

echo "=== 3. Benchmark ducc0 0.42.0 native (-march=native) ==="
run_suite "ducc0_0.42_native" "$SPEED_VENV" ""

echo "=== 4. Diagnose float32 nside=4096 issue ==="
export OMP_NUM_THREADS=32
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=32"
"$SPEED_VENV/bin/python" benchmarks/bench_step1_ducc.py --diag-f32 --nthreads 32

echo "=== DONE ==="
