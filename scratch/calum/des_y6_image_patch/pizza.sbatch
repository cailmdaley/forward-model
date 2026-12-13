#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-pizza
#SBATCH --time=3:00:00
#SBATCH --mem-per-cpu=7G  # 5G per core OOM-killed two 1000-slice griz tasks; 7G ran clean
#SBATCH --cpus-per-task=8
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/logs/%x-%A_%a.out
# usage: [PIZZA_CONFIG=other.yaml] [PIZZA_SEED=n] [PIZZA_BANDS=riz] sbatch --export=ALL pizza.sbatch TILE [RANGE]
#   Default griz with DES's v10 metadetect config unchanged (shear and detection on r,i,z; g gives
#   the fluxes DES's cuts need). PIZZA_BANDS=riz uses config/metadetect-v10-riz.yaml.
#   cell coadds (des-pizza-cutter via run_pizza_cutter.py, Y6 v15 with the CP header WCS) for r, i, z, then
#   metadetection (pizza-cutter-metadetect, Y6 v10 on r,i,z). RANGE, e.g. 0:40, limits both
#   to the first slices for a timing test; outputs go to data/TILE/pizza[-RANGE]/. PIZZA_SEED
#   replaces the tile's seed (outputs then in .../pizza[-RANGE]-sSEED/): the coadd seed draws the
#   noise images metadetect's correction adds, so a second seed is the run-to-run null.
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
export OMP_NUM_THREADS=1
export MEDS_DIR=$D/data  # pizza-cutter records it in the MEDS metadata and requires it set
export PATH=$D/bin:$PATH  # fpack stand-in (bin/fpack); the Alliance cfitsio has no fpack
T=$1
R=${2:-}
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && [ -z "$R" ]; then
  # full tile as an array of 1000-slice ranges (each ~80 min for griz on 8 cores; rule 7: <= 3 h):
  #   sbatch --array=0-9 pizza.sbatch TILE
  A=$((SLURM_ARRAY_TASK_ID * 1000)); B=$((A + 1000)); [ $B -gt 9801 ] && B=9801
  R=$A:$B
fi
OUT=$D/data/$T/pizza${R:+-${R/:/-}}${PIZZA_SEED:+-s$PIZZA_SEED}
mkdir -p $OUT
SEED=${PIZZA_SEED:-$(python -c "import zlib;print(zlib.crc32(b'$T') % 2**30)")}
RANGE_ARGS=${R:+--range=$R}

BANDS=${PIZZA_BANDS:-griz}
MDET_CONFIG=config/metadetect-v10.yaml; [ "$BANDS" = griz ] || MDET_CONFIG=config/metadetect-v10-$BANDS.yaml
meds=()
for b in $(echo $BANDS | grep -o .); do
  m=$OUT/${T}_${b}_meds-pizza-slices.fits.fz
  time python run_pizza_cutter.py --config ${PIZZA_CONFIG:-config/des-pizza-slices-y6-v15-cp.yaml} \
    --info data/$T/info/${T}_${b}_info.yaml --output-path $m --seed $SEED \
    --n-jobs $SLURM_CPUS_PER_TASK --tmpdir $SLURM_TMPDIR --log-level info $RANGE_ARGS
  meds+=($m)
done

time run-metadetect-on-slices --config $MDET_CONFIG --output-path $OUT \
  --seed $SEED --n-jobs $SLURM_CPUS_PER_TASK --tmpdir $SLURM_TMPDIR --band-names $BANDS \
  --log-level info $RANGE_ARGS "${meds[@]}"
ls -la $OUT
