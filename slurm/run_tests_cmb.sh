#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-cmb-tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model-cmbkappa/logs/tests_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model-cmbkappa/logs/tests_%j.err

set -euo pipefail
WORKTREE=/project/def-waerbeke/cdaley/forward-model-cmbkappa
cd "$WORKTREE"
mkdir -p logs

module load python/3.12.4
source /project/def-waerbeke/cdaley/forward-model/.venv/bin/activate

# Ensure pytest imports this worktree's src, not the main checkout's editable install
export PYTHONPATH="$WORKTREE/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-4}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data

python -c "import narcissus; print('Importing narcissus from:', narcissus.__file__)"
pytest -v "${@:-tests/}"
