#!/bin/bash
#SBATCH --job-name=delta12-cl-xip
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst12_cl_xip_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-delta12/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HEALPY_DATAPATH="/project/6001537/cmurray/holiday_watershed/healpy_data"

python /project/6001537/cmurray/holiday_watershed/narcissus-delta12/scripts/run_delta_burst12_footprint_cl_xip.py
