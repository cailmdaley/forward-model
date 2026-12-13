#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity/simsL_%j.log
# Large-galaxy truth sets (one prep per z bin), 48 jobs per truth
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity
for k in 0 1 2; do
  [ -f $X/jobs_L$k.json ] || K=48 EXCLUDE=$X/truth_all/meta.json ~/intrinsic_alignments/.venv/bin/python purity_sample.py /scratch/cmurray/tractor_sims/boundary/census_all.parquet $X/truth_L$k $X/jobs_L$k.json
  ./apptainer.sh purity.py --truth $X/truth_L$k --jobs $X/jobs_L$k.json --out $X/sims_L$k.jsonl --procs 94 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
done
