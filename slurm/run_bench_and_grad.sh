#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model/logs/bench_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model/logs/bench_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model
mkdir -p logs plots results

module load python/3.12.4
source .venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data
export MPLCONFIGDIR=${SLURM_TMPDIR:-/tmp}/matplotlib
mkdir -p "$MPLCONFIGDIR"

# Run each benchmark as a fresh top-level process for uncontaminated VmHWM peak RSS
echo "=== Fresh-process benchmarks (4 cores) ==="
B_G256=$(python benchmarks/bench_single.py --code glass --inputs results/bench_inputs_nside256.npz --nside 256 --lmax 512 --nruns 5 --nthreads 4 | tail -n 1)
echo "$B_G256"
B_F256=$(python benchmarks/bench_single.py --code narcissus --inputs results/bench_inputs_nside256.npz --nside 256 --lmax 512 --nruns 5 --nthreads 4 | tail -n 1)
echo "$B_F256"
B_G1024=$(python benchmarks/bench_single.py --code glass --inputs results/bench_inputs_nside1024.npz --nside 1024 --lmax 2048 --nruns 5 --nthreads 4 | tail -n 1)
echo "$B_G1024"
B_F1024=$(python benchmarks/bench_single.py --code narcissus --inputs results/bench_inputs_nside1024.npz --nside 1024 --lmax 2048 --nruns 5 --nthreads 4 | tail -n 1)
echo "$B_F1024"

echo "=== Updated gradient diagnostic (nside=256) ==="
PYTHONPATH=. python -u - <<PYEOF
import json
from pathlib import Path
from benchmarks.validate_vs_glass import setup_cosmology_and_cls, run_gradients_demo

metrics_path = Path("results/validation_metrics.json")
summary = json.loads(metrics_path.read_text())

bench_raw = [
    json.loads('''$B_G256'''),
    json.loads('''$B_F256'''),
    json.loads('''$B_G1024'''),
    json.loads('''$B_F1024'''),
]
for b in bench_raw:
    b["nthreads"] = 4
summary["benchmarks"] = bench_raw

setup_256 = setup_cosmology_and_cls(lmax=512, n_shells=5, ncorr=3)
summary["gradients"] = run_gradients_demo(setup_256, nthreads=4)
metrics_path.write_text(json.dumps(summary, indent=2))
print("Updated validation_metrics.json successfully.")
PYEOF
