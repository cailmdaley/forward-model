#!/bin/bash
#SBATCH --job-name=r3w6_pop3x2pt
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/logs/%x-%j.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-24}
module load StdEnv/2023 python/3.12.4 arrow/24.0.0
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export HEALPY_DATAPATH=/project/6001537/cmurray/holiday_watershed/healpy_data
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/src:${EBROOTARROW}/lib/python3.12/site-packages:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$C"

mkdir -p /project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/logs

echo "=== Running pytest (population, population_mirror, wsys) ==="
pytest /project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/tests/test_population.py \
       /project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/tests/test_population_mirror.py \
       /project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/tests/test_wsys.py -v

echo "=== Running end-to-end population-to-3x2pt validation ==="
python -u /project/6001537/cmurray/holiday_watershed/narcissus-river3-w6/scripts/validate_unions_population_to_3x2pt.py \
    --n-mocks 6 \
    --n-subfields 6 \
    --area-subfield 3.0
