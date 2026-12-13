#!/bin/bash
#SBATCH --job-name=mdet
#SBATCH --account=def-mjhudson
#SBATCH --output=/scratch/cmurray/mdet/logs/%x-%j.out
# usage: sbatch [--cpus-per-task N --mem M --time T] tile.sbatch OUTDIR TILE [run_tile.py options]
module load StdEnv/2023 python/3.11.5 >/dev/null 2>&1
source /project/6001537/cmurray/metadetect/venv/bin/activate
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MPLBACKEND=Agg
OUT=$1; TILE=$2; shift 2
mkdir -p "$OUT"
echo "host $(hostname) cpus $SLURM_CPUS_PER_TASK start $(date -u +%FT%TZ)"
python /scratch/cmurray/mdet/wt/research/metadetect/run_tile.py "$TILE" "$OUT" --nproc "$SLURM_CPUS_PER_TASK" "$@"
rc=$?
echo "end $(date -u +%FT%TZ) rc $rc"
exit $rc
