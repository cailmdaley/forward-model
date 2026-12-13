#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --output=/scratch/cmurray/mdet/logs/%x-%A_%a.out
# usage: sbatch --array=1-N[%K] [resources] array.sbatch TILELIST OUTDIR [run_tile.py options]
TILE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1"); OUT=$2; shift 2
exec bash /scratch/cmurray/mdet/wt/research/metadetect/jobs/tile.sbatch "$OUT" "$TILE" "$@"
