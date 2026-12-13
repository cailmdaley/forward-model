#!/bin/bash
# python inside legacypipe DR10.0.1; usage: apptainer.sh script.py args...
module load apptainer/1.3.5 >/dev/null 2>&1
# --cleanenv drops host variables; APPTAINERENV_ ones are passed in
export APPTAINERENV_OMP_NUM_THREADS=1 APPTAINERENV_MKL_NUM_THREADS=1 APPTAINERENV_OPENBLAS_NUM_THREADS=1 APPTAINERENV_NUMEXPR_NUM_THREADS=1
exec apptainer exec --cleanenv -B /project/6001537/cmurray -B /scratch/cmurray -B $HOME/research/tractor-shape-sims \
   --pwd $HOME/research/tractor-shape-sims /project/6001537/cmurray/tractor_sims/containers/legacypipe_DR10.0.1.sif python "$@"
