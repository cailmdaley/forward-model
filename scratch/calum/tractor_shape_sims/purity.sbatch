#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity/sims_%j.log
# Class purity: CANDELS star-forming truths of all morphologies at census res/S/N (resumes)
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity
[ -f $X/jobs.json ] || ~/intrinsic_alignments/.venv/bin/python purity_sample.py /scratch/cmurray/tractor_sims/boundary/census_all.parquet $X/truth_all $X/jobs.json
./apptainer.sh purity.py --truth $X/truth_all --jobs ${JOBS:-$X/jobs.json} --out $X/${OUT:-sims.jsonl} --procs ${PROCS:-94} ${LIMIT:+--limit $LIMIT} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
