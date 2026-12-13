#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 1:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/wing_%j.log
# Synthetic Sersic truths, whole and truncated as the HST quiescent truths are, at red-census spheroid placements
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity_red
W=$X/wing
[ -f $W/jobs.json ] || ~/intrinsic_alignments/.venv/bin/python wing_test.py $W $X/jobs_q0.json,$X/jobs_q1.json,$X/jobs_q2.json $X/truth_q0,$X/truth_q1,$X/truth_q2 200
./apptainer.sh purity.py --truth $W --jobs $W/jobs.json --out $W/sims.jsonl --procs 94 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
