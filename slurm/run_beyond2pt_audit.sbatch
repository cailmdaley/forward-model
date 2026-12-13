#!/bin/bash
#SBATCH --job-name=r3w3_b2pt
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=01:15:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/logs/%x-%j.out
set -euo pipefail
C=${SLURM_CPUS_PER_TASK:-24}
module load StdEnv/2023 python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
export HEALPY_DATAPATH=/project/6001537/cmurray/holiday_watershed/healpy_data
export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=$C
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec python -u /project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/scripts/validate_unions_beyond2pt_audit.py \
    --n-mocks 160 \
    --n-deriv 16 \
    --nthreads "$C" \
    --out-json /project/6001537/cmurray/holiday_watershed/narcissus-river3-w3/results/unions_beyond2pt_audit.json \
    --out-fig-gain /project/6001537/cmurray/holiday_watershed/figures/r3_w3_beyond2pt_info_gain.png \
    --out-fig-sys /project/6001537/cmurray/holiday_watershed/figures/r3_w3_beyond2pt_systematics_audit.png
