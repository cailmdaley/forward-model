#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-paint-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-paint/logs/bench_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-paint/logs/bench_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model-paint
mkdir -p logs docs/plots results

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

export PYTHONPATH=/project/def-waerbeke/cdaley/forward-model-paint/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-16}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/matplotlib
mkdir -p "$MPLCONFIGDIR"

OUT_JSONL=results/paint_bench.jsonl
rm -f "$OUT_JSONL"

run_case() {
    echo ">>> $*"
    LINE=$(python -u benchmarks/bench_paint_scale.py --nthreads 16 "$@" | tail -n 1)
    echo "$LINE" | tee -a "$OUT_JSONL"
}

echo "=== lmax=2048 scaling (float64, reduced_shear=True, kappa+gamma) ==="
run_case --lmax 2048 --npts 1000000 --dtype float64 --reduced-shear
run_case --lmax 2048 --npts 10000000 --dtype float64 --reduced-shear
run_case --lmax 2048 --npts 100000000 --dtype float64 --reduced-shear --block-size 16000000
run_case --lmax 2048 --npts 100000000 --dtype float32 --reduced-shear --block-size 16000000

echo "=== lmax=8192 scaling (float64, reduced_shear=True, kappa+gamma) ==="
run_case --lmax 8192 --npts 1000000 --dtype float64 --reduced-shear
run_case --lmax 8192 --npts 10000000 --dtype float64 --reduced-shear
run_case --lmax 8192 --npts 100000000 --dtype float64 --reduced-shear --block-size 16000000

echo "=== lmax=8192 chunk-size sweep at N=1e8 (float32, reduced_shear=True) ==="
run_case --lmax 8192 --npts 100000000 --dtype float32 --reduced-shear --block-size 8000000
run_case --lmax 8192 --npts 100000000 --dtype float32 --reduced-shear --block-size 16000000
run_case --lmax 8192 --npts 100000000 --dtype float32 --reduced-shear --block-size 32000000
run_case --lmax 8192 --npts 100000000 --dtype float32 --reduced-shear

echo "=== lmax=8192 shear-only (reduced_shear=False) and UNIONS 4-bin 1.4e8 ==="
run_case --lmax 8192 --npts 100000000 --dtype float32 --block-size 16000000
run_case --lmax 8192 --npts 140000000 --dtype float32 --nbins 4 --reduced-shear --block-size 35000000
run_case --lmax 8192 --npts 140000000 --dtype float32 --nbins 4 --block-size 35000000

echo "=== Check ducc0 GRAD_ONLY vs STANDARD timing at lmax=8192, N=1e7 ==="
python -u - <<'PYEOF'
import json, time, ducc0, numpy as np
lmax = 8192
nalm = (lmax + 1) * (lmax + 2) // 2
rng = np.random.default_rng(0)
alm_e = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(np.complex64) * 1e-5
alm_eb = np.vstack([alm_e, np.zeros_like(alm_e)])
loc = np.column_stack([rng.uniform(0.05, np.pi - 0.05, 10_000_000), rng.uniform(0, 2*np.pi, 10_000_000)])
for mode, a in [("STANDARD", alm_eb), ("GRAD_ONLY", alm_e)]:
    t0 = time.perf_counter()
    _ = ducc0.sht.synthesis_general(alm=a, spin=2, lmax=lmax, loc=loc, epsilon=1e-5, nthreads=16, mode=mode)
    dt = time.perf_counter() - t0
    print(json.dumps({"check": "grad_only_vs_standard", "lmax": lmax, "npts": 10_000_000, "mode": mode, "wall_s": dt}), flush=True)
PYEOF
