#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/runs/prod_%j.log
# usage: [ONLY="0 5 9"] [PROCS=94] sbatch prod.sbatch <jobs.json> <out.jsonl>   (resumes)
cd ~/research/tractor-shape-sims
./apptainer.sh run_prod.py --jobs $1 --out $2 ${ONLY:+--only $ONLY} --procs ${PROCS:-94} 2>&1 | grep -v -E "Saturmap|Satmap"
