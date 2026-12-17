#!/bin/bash
#SBATCH --job-name=delta19-s2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst19_stage2_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-db19/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"

python /project/6001537/cmurray/holiday_watershed/narcissus-db19/scripts/run_delta_burst19_hsm_sims_and_shear.py
