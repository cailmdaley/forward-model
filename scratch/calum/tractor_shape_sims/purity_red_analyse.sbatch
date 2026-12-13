#!/bin/bash
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:45:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/analyse_%j.log
# Red class make-up analysis: both pools (an/), quiescent only (an_q/), blur < 0.5 (an_blur05/), with figures
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity_red
O=/scratch/cmurray/unions_3x2pt/magnification/ia/orient
PY=~/intrinsic_alignments/.venv/bin/python
SIMS=$X/sims_q0.jsonl,$X/sims_q1.jsonl,$X/sims_q2.jsonl,$X/sims_sf_all.jsonl,$X/sims_sf_L0.jsonl,$X/sims_sf_L1.jsonl,$X/sims_sf_L2.jsonl
M=$X/truth_q0/meta_galfit.json,$X/truth_q1/meta_galfit.json,$X/truth_q2/meta_galfit.json,$X/truth_sf_all/meta_galfit.json,$X/truth_sf_L0/meta_galfit.json,$X/truth_sf_L1/meta_galfit.json,$X/truth_sf_L2/meta_galfit.json
A="$SIMS /scratch/cmurray/tractor_sims/boundary/census_red.parquet $O/sm_red_sph_z0_gridu.json $O/orient_fit_grid.json"
T="$M Q,Q,Q,SF,SF,SF,SF $X/valley"
$PY purity_red_analyse.py $A $X/an $T
POOLS=Q $PY purity_red_analyse.py $A $X/an_q $T
BLUR=0.5 $PY purity_red_analyse.py $A $X/an_blur05 $T
for d in an an_q an_blur05; do $PY purity_red_fig.py $X/$d $X/$d/fig_purity_red.png /scratch/cmurray/tractor_sims/boundary/census_red.parquet; done
