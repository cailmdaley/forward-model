#!/bin/bash
#SBATCH --output=/project/6001537/cmurray/psf_improved/m2_twin/logs/%x-%A_%a.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-1}
module load StdEnv/2023 python/3.11.5
source /home/cmurray/genshear/.venv/bin/activate
export JAX_PLATFORMS=cpu
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$C"
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
cd /project/6001537/cmurray/psf_improved/m2_twin
exec python "$@"
