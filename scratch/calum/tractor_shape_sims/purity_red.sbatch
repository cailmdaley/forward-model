#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/sims_%j.log
# Red class make-up: UVJ-quiescent CANDELS truths of all morphologies at the res/S/N of red LSx galaxies (resumes).
# One truth set per z bin (truth_q<k>, prep_candels.py --quiescent --bins k), so each bin draws on its whole stretch window.
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity_red
C=/scratch/cmurray/tractor_sims/boundary/census_red.parquet
for k in 0 1 2; do
  [ -f $X/jobs_q$k.json ] || K=${K:-32} ~/intrinsic_alignments/.venv/bin/python purity_sample.py $C $X/truth_q$k $X/jobs_q$k.json
  ./apptainer.sh purity.py --truth $X/truth_q$k --jobs $X/jobs_q$k.json --out $X/sims_q$k.jsonl --procs ${PROCS:-94} ${LIMIT:+--limit $LIMIT} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
done
