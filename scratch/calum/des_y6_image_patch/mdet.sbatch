#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-mdet
#SBATCH --time=6:00:00
#SBATCH --mem-per-cpu=4G
#SBATCH --cpus-per-task=8
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%j.out
# usage: [PIZZA_BANDS=riz] sbatch --export=ALL mdet.sbatch TILE RANGE SEED OUTDIR
#   metadetection alone (Y6 v10 on r,i,z) on the MEDS files pizza.sbatch left in
#   data/TILE/pizza-RANGE/, with its own seed: a second seed on the same coadds measures
#   metadetect's run-to-run noise, the null for the object-by-object comparison with DES.
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
export OMP_NUM_THREADS=1
export PATH=$D/bin:$PATH
T=$1; R=$2; SEED=$3; OUT=$4
BANDS=${PIZZA_BANDS:-griz}
MDET_CONFIG=config/metadetect-v10.yaml; [ "$BANDS" = griz ] || MDET_CONFIG=config/metadetect-v10-$BANDS.yaml
M=$D/data/$T/pizza-${R/:/-}
mkdir -p $OUT
time run-metadetect-on-slices --config $MDET_CONFIG --output-path $OUT \
  --seed $SEED --n-jobs $SLURM_CPUS_PER_TASK --tmpdir $SLURM_TMPDIR --band-names $BANDS \
  --log-level info --range=$R $(for b in $(echo $BANDS | grep -o .); do echo $M/${T}_${b}_meds-pizza-slices.fits.fz; done)
ls -la $OUT
