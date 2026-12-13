#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/devgap/sims_%j.log
# DIR=devgap/profiles TRUTHS=... VARIANTS=... for the second run
# Truths rendered with perturbed PSFs / sky, fitted with the brick's PsfEx model (devgap.py). LIMIT=n for a smoke run.
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity_red
D=/scratch/cmurray/tractor_sims/${DIR:-devgap}
[ -f $D/jobs.json ] || ~/intrinsic_alignments/.venv/bin/python devgap.py jobs $D $X/jobs_q0.json,$X/jobs_q1.json,$X/jobs_q2.json 60
APPTAINERENV_LIMIT=${LIMIT:-} APPTAINERENV_VARIANTS=${VARIANTS:-base,blur05,blur10,blur20,wing02,wing05,wing10,ped03,ped10} ./apptainer.sh devgap.py run $D/jobs.json $D/${OUT:-sims}.jsonl ${PROCS:-94} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
