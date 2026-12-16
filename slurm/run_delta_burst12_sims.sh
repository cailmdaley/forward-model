#!/bin/bash
#SBATCH --job-name=delta12-chrom-sims
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=/project/6001537/cmurray/holiday_watershed/delta/burst12_chrom_sims_%j.log

set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.12.4 arrow
source /project/6001537/cmurray/holiday_watershed/venvs/narcissus/bin/activate
set -u

export PYTHONPATH="/project/6001537/cmurray/holiday_watershed/narcissus-delta12/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HEALPY_DATAPATH="/project/6001537/cmurray/holiday_watershed/healpy_data"

python /project/6001537/cmurray/holiday_watershed/narcissus-delta12/scripts/run_delta_burst12_empirical_chrom_sims.py
