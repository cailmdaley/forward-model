#!/bin/bash
#SBATCH -c 64
#SBATCH --mem=128G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/shear_%j.log
# lensing-shear response of DR10 Tractor SHAPE_R / SHAPE_E for LSx blue discs at the 4-6 kpc cells
set -e
cd ~/research/tractor-shape-sims
R=/scratch/cmurray/tractor_sims/runs
[ -f $R/shear_jobs.json ] || ~/intrinsic_alignments/.venv/bin/python shear_sample.py $R/shear_jobs.json 60
./apptainer.sh shear.py --jobs $R/shear_jobs.json --out $R/shear_smoke.jsonl --limit 3 --noise 1 --procs 3 2>&1 | grep -v -E "Saturmap|Satmap"
./apptainer.sh shear.py --jobs $R/shear_jobs.json --out $R/shear.jsonl --noise 4 --procs 62 2>&1 | grep -v -E "Saturmap|Satmap"
