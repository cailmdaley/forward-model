#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=fm-speed-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-speed/logs/tests_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-speed/logs/tests_%j.err

set -euo pipefail
WORKDIR=/project/def-waerbeke/cdaley/forward-model-speed
cd "$WORKDIR"
mkdir -p logs

module load python/3.12.4
source .venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-8}"
export HEALPY_DATAPATH=$WORKDIR/.healpy_data

python -c "import ducc0, narcissus; print('ducc0:', ducc0.__version__, ducc0.__file__); print('narcissus:', narcissus.__file__)"
pytest -v tests/
