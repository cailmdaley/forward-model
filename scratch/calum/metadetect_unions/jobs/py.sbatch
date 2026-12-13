#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --output=/scratch/cmurray/mdet/logs/%x-%j.out
# usage: sbatch [resources] py.sbatch SCRIPT.py [args]   (scripts in research/metadetect)
module load StdEnv/2023 python/3.11.5 >/dev/null 2>&1
source /project/6001537/cmurray/metadetect/venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MPLBACKEND=Agg
cd /scratch/cmurray/mdet/wt/research/metadetect
S=$1; shift
python "$S" "$@"
rc=$?; echo "rc $rc"; exit $rc
