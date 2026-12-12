#!/bin/bash
#SBATCH --account=def-waerbeke_cpu
#SBATCH --job-name=narcissus-nu-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=/project/def-waerbeke/cdaley/forward-model/logs/neutrino_cb_check_%j.out
#SBATCH --error=/project/def-waerbeke/cdaley/forward-model/logs/neutrino_cb_check_%j.err

set -euo pipefail
cd /project/def-waerbeke/cdaley/forward-model
mkdir -p logs docs/plots results

module load python/3.12.4
source .venv/bin/activate

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${SLURM_CPUS_PER_TASK:-8}"
export HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data
export MPLCONFIGDIR=/tmp/mpl_cdaley_${SLURM_JOB_ID}
mkdir -p "$MPLCONFIGDIR"

python benchmarks/check_neutrino_cb.py "$@"
