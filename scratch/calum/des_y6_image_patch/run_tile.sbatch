#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-run
#SBATCH --time=8:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=7G
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/patch/logs/%x-%j.out
# usage: sbatch run_tile.sbatch TILE   (after stage_tile.sbatch TILE)  -> patch/tiles/TILE/
#   Patch stream, step 2 of 2, in $SLURM_TMPDIR: Piff griz, pizza-cutter cell coadds (v15) and
#   metadetect (v10, griz) on the whole tile, the gate against DES, then keep the catalogue, the
#   gate and the QA (incl. the Piff-failure grid) and delete the staged tar.
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
T=$1
N=$SLURM_CPUS_PER_TASK
PIZZA_JOBS=${PIZZA_JOBS:-12}   # 16 workers ran out of 112G on tiles with more epochs than the pilot
export OMP_NUM_THREADS=1
export IP_DATA=$SLURM_TMPDIR/data
export MEDS_DIR=$IP_DATA          # pizza-cutter records it in the MEDS metadata and requires it set
export PATH=$D/bin:$PATH          # fpack stand-in
W=$IP_DATA/$T
mkdir -p $IP_DATA
# Every run sits at the 112G cap (file cache counts), and a pizza worker OOM-killed at 98% of a band hangs
# the job (6 Dec: tiles 2, 4, 6). Log the cgroup's anon and file memory each minute to see the real need.
CG=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
(while sleep 60; do echo "$(date +%T) $(awk '$1=="anon"||$1=="file"{printf "%s=%.1fG ", $1, $2/2^30}' $CG/memory.stat)"; done) \
  > $D/patch/logs/mem-$SLURM_JOB_ID.txt 2>&1 &
MEMLOG=$!
trap 'kill $MEMLOG 2>/dev/null' EXIT
tar -C $IP_DATA -xf $D/patch/stage/$T.tar
OLD=$(cat $W/stage_root.txt)
sed -i "s#$OLD#$IP_DATA#g" $W/info/*.yaml   # the info yamls carry absolute paths from the staging job

for B in g r i z; do
  pids=()
  for k in $(seq 0 $((N - 1))); do
    python -P run_piff_tile.py $T $B --ntasks $N --task $k > $W/piff_${B}_$k.log 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}" || echo "a Piff task exited non-zero; merge reports what is missing"   # not a bare wait: it also waits for the memory logger, forever (7 Dec)
  python merge_piff_info.py $T $B
  python rekey_piff_chipnum.py $T $B
  python piff_vs_des.py $T $B
  python piff_grid_qa.py $T $B $N
done

OUT=$W/pizza-0-9801
mkdir -p $OUT
SEED=$(python -c "import zlib;print(zlib.crc32(b'$T') % 2**30)")
meds=()
for b in g r i z; do
  m=$OUT/${T}_${b}_meds-pizza-slices.fits.fz
  timeout 90m python run_pizza_cutter.py --config config/des-pizza-slices-y6-v15-cp.yaml \
    --info $W/info/${T}_${b}_info.yaml --output-path $m --seed $SEED \
    --n-jobs $PIZZA_JOBS --tmpdir $SLURM_TMPDIR --log-level info --range=0:9801
  meds+=($m)
done
run-metadetect-on-slices --config config/metadetect-v10.yaml --output-path $OUT \
  --seed $SEED --n-jobs $N --tmpdir $SLURM_TMPDIR --band-names griz \
  --log-level info --range=0:9801 "${meds[@]}"
python match_gate.py $T --run $W

K=$D/patch/tiles/$T
mkdir -p $K
cp $OUT/${T}_metadetect-v10_mdetcat_range*.fits $OUT/*healsparse-mask.hs $K/
(cd $W && tar -cf $K/qa.tar $(ls -d gate qa info inputs_vs_des.json prep_ledger.json fetch_subset.json selected.json 2>/dev/null))
du -sh $K
rm $D/patch/stage/$T.tar
