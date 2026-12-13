#!/bin/bash
#SBATCH --job-name=river-twin
#SBATCH --output=/scratch/cmurray/psf_improved/logs/%x-%j.log
# Run the sp_validation#528 image-sim workflow (PR head 79e1d48, clone on scratch) on the river's twin, inside this
# allocation (local executor, every rule in the pr528 image).
#   ~/bin/sbatch-fair -c 32 --mem=128G -t 12:00:00 job_twin.sh CONFIG.yaml TARGET [snakemake args...]
# Restartable: unions-twin skips finished exposures and tiles; snakemake reruns what is missing.
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 apptainer/1.4.5
source /project/6001537/cmurray/is_it_all_psfex/patch/smk-env/bin/activate   # read only
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 APPTAINER_CACHEDIR=$SLURM_TMPDIR/apt
CFG=$1; TARGET=$2; shift 2
cd /scratch/cmurray/psf_improved/simsurvey/sp_validation
echo "twin: sp_validation at $(git rev-parse HEAD), config $CFG, target $TARGET"
# TWIN_UNLOCK=1: a follow-up to a job killed at its time limit, whose snakemake lock is still held
[ -n "$TWIN_UNLOCK" ] && snakemake -s workflow/image_sims/Snakefile --profile workflow/profiles/nibi --configfile "$CFG" --cores 1 --unlock
snakemake -s workflow/image_sims/Snakefile --profile workflow/profiles/nibi --configfile "$CFG" \
  -j ${SLURM_CPUS_PER_TASK} --rerun-incomplete "$TARGET" "$@"
