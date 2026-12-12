#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fwdmodel-main-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model/logs/main_bench_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model/logs/main_bench_%j.err

set -euo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model
cd "$WORKDIR"
mkdir -p logs results

module load python/3.12.4 arrow
source .venv/bin/activate

export PYTHONPATH="$WORKDIR/src:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HEALPY_DATAPATH="$WORKDIR/.healpy_data"
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib"
mkdir -p "$MPLCONFIGDIR"

echo "Node: $(hostname)"
python -c "import ducc0, jax, jaxbind, glass, healpy; print('ducc0:', ducc0.__version__, 'jax:', jax.__version__, 'jaxbind:', jaxbind.__version__, 'glass:', glass.__version__, 'healpy:', healpy.__version__)"

echo "=== 1. Verify import without GalSim ==="
python -c "
import sys
sys.modules['galsim'] = None
import fwdmodel
import fwdmodel.contracts
assert 'fwdmodel.pixel' not in sys.modules
print('OK: fwdmodel and fwdmodel.contracts import cleanly without GalSim; fwdmodel.pixel not loaded')
"

OUT_4C="$WORKDIR/results/bench_main_4core.jsonl"
OUT_32C="$WORKDIR/results/bench_main_32core.jsonl"
OUT_4096="$WORKDIR/results/bench_main_stream_4096.jsonl"
rm -f "$OUT_4C" "$OUT_32C" "$OUT_4096"

run_one() {
    local outfile=$1
    local tag=$2
    local nt=$3
    shift 3
    export OMP_NUM_THREADS=$nt
    export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$nt"
    echo "[$(date +%H:%M:%S)] tag=$tag nt=$nt args=$*"
    python benchmarks/bench_speed.py --nthreads "$nt" "$@" \
        | tail -n 1 \
        | python -c "import sys,json; d=json.loads(sys.stdin.read()); d['tag']='$tag'; print(json.dumps(d))" \
        | tee -a "$outfile"
}

echo "=== 2. 4-core VALIDATION.md head-to-head (nside=256 and 1024) ==="
for ns in 256 1024; do
    run_one "$OUT_4C" "glass_${ns}_4c"          4 --code glass --nside "$ns" --nruns 5
    run_one "$OUT_4C" "hpx_pix1_f64_${ns}_4c"   4 --code fwdmodel --mode hpx_pix1_f64 --nside "$ns" --nruns 5
    run_one "$OUT_4C" "gl_to_hpx_f64_${ns}_4c"  4 --code fwdmodel --mode gl_to_hpx_f64 --nside "$ns" --nruns 5
    run_one "$OUT_4C" "gl_to_alm_f64_${ns}_4c"  4 --code fwdmodel --mode gl_to_alm_f64 --nside "$ns" --nruns 5 --skip-solve
    run_one "$OUT_4C" "gl_to_hpx_f32_${ns}_4c"  4 --code fwdmodel --mode gl_to_hpx_f32 --nside "$ns" --nruns 5 --skip-solve
done

echo "=== 3. 32-core head-to-head (nside=1024 and 2048) ==="
for ns in 1024 2048; do
    nruns=5
    if [ "$ns" = "2048" ]; then nruns=3; fi
    run_one "$OUT_32C" "glass_${ns}_32c"          32 --code glass --nside "$ns" --nruns "$nruns" --skip-solve
    run_one "$OUT_32C" "hpx_pix1_f64_${ns}_32c"   32 --code fwdmodel --mode hpx_pix1_f64 --nside "$ns" --nruns "$nruns" --skip-solve
    run_one "$OUT_32C" "gl_to_hpx_f64_${ns}_32c"  32 --code fwdmodel --mode gl_to_hpx_f64 --nside "$ns" --nruns "$nruns" --skip-solve
    run_one "$OUT_32C" "gl_to_alm_f64_${ns}_32c"  32 --code fwdmodel --mode gl_to_alm_f64 --nside "$ns" --nruns "$nruns" --skip-solve
    run_one "$OUT_32C" "gl_to_hpx_f32_${ns}_32c"  32 --code fwdmodel --mode gl_to_hpx_f32 --nside "$ns" --nruns "$nruns" --skip-solve
    run_one "$OUT_32C" "gl_to_alm_f32_${ns}_32c"  32 --code fwdmodel --mode gl_to_alm_f32 --nside "$ns" --nruns "$nruns" --skip-solve
done

echo "=== 4. Streaming checkpointed value_and_grad at nside=4096, lmax=8192, S=20 (32 cores) ==="
export OMP_NUM_THREADS=32
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=32"
for cfg in "GL float64" "GL float32" "healpix float64" "healpix float32"; do
    read -r grid dtype <<< "$cfg"
    echo "[$(date +%H:%M:%S)] stream_4096 grid=$grid dtype=$dtype"
    python benchmarks/bench_stream_4096.py --nside 4096 --lmax 8192 --nshells 20 --ncorr 3 --grid "$grid" --dtype "$dtype" --nthreads 32 \
        | tail -n 1 | tee -a "$OUT_4096"
done

echo "=== ALL DONE ==="
