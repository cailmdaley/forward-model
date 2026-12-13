#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/boundary/sims_%j.log
# EXP/SER boundary: paired-noise shear sims of census-matched LSx blue discs (resumes)
set -e
cd ~/research/tractor-shape-sims
B=/scratch/cmurray/tractor_sims/boundary
[ -f $B/jobs.json ] || ~/intrinsic_alignments/.venv/bin/python boundary_sample.py $B/census.parquet $B/jobs.json
./apptainer.sh boundary.py --jobs $B/jobs.json --out $B/sims.jsonl --noise ${NOISE:-12} --g 0.02 --procs ${PROCS:-94} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
