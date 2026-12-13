#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity/analyse_%j.log
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity
~/intrinsic_alignments/.venv/bin/python purity_analyse.py $X/sims.jsonl,$X/sims_L0.jsonl,$X/sims_L1.jsonl,$X/sims_L2.jsonl /scratch/cmurray/tractor_sims/boundary/census_all.parquet $X/orient_fit_fine.json $X/an
for c in f_n2 f_B; do ~/intrinsic_alignments/.venv/bin/python purity_consequence.py $X/an/purity.csv $X/orient_fit_fine.json $X/an/consequence_$c.json $c; done
