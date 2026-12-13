#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/rex/sims_%j.log
# REX edge: paired-noise shear sims, real CANDELS truths drawn to match each census galaxy's class (resumes)
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/rex
[ -f $X/jobs.json ] || ~/intrinsic_alignments/.venv/bin/python rex_sample.py /scratch/cmurray/tractor_sims/boundary/census_rex.parquet $X/jobs.json $X/counts.json
./apptainer.sh rex_edge.py --truth $X/truth_rex --jobs ${JOBS:-$X/jobs.json} --out $X/${OUT:-sims.jsonl} --g 0.02 --procs ${PROCS:-94} ${LIMIT:+--limit $LIMIT} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
