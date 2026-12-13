#!/bin/bash
#SBATCH --account=def-mjhudson
#SBATCH --job-name=ip-stage
#SBATCH --time=4:00:00
#SBATCH --mem=24G
#SBATCH --cpus-per-task=4
#SBATCH --output=/project/6001537/cmurray/des_y6_redo/image_patch/patch/logs/%x-%j.out
# usage: sbatch stage_tile.sbatch TILE   -> patch/stage/TILE.tar (then run_tile.sbatch TILE)
#   Patch stream, step 1 of 2, in $SLURM_TMPDIR: list the CP exposures, DES's CCD epochs on the tile,
#   fetch only those CCDs (the archive's ?hdus= subsets), prep griz, and pack the prepped tile as one
#   tar file, so /project holds one file per tile in flight (its file quota is nearly full).
set -eo pipefail
source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
module load StdEnv/2023 gcc python/3.11.5 arrow/23.0.1
D=/project/6001537/cmurray/des_y6_redo/image_patch
source $D/.venv/bin/activate
cd $D
T=$1
export IP_DATA=$SLURM_TMPDIR/data
W=$IP_DATA/$T
mkdir -p $W
python fetch_tile_cp.py $T $W --bands g,r,i,z --list-only
python inputs_vs_des.py $T
# A failed exposure is recorded in fetch_subset.json and prep skips it, as in the pilot. More than 2 still
# failing after fetch's retry passes means the archive is down, not a bad file: stop before packing.
python fetch_tile_cp.py $T $W --bands g,r,i,z --subset-from $W/inputs_vs_des.json --streams 8 \
  || echo "some exposures failed: see fetch_subset.json"
NF=$(python -c "import json;print(len(json.load(open('$W/fetch_subset.json'))['failed']))")
[ "$NF" -le 2 ] || { echo "$NF exposures failed to fetch: not staging $T"; exit 1; }
python -P prep_tile_cp.py $T --bands g,r,i,z
rm -f $W/c4d_*.fits.fz $W/manifest.json
echo $IP_DATA > $W/stage_root.txt
du -sh $W; find $W | wc -l
tar -C $IP_DATA -cf $D/patch/stage/$T.tar.part $T
mv $D/patch/stage/$T.tar.part $D/patch/stage/$T.tar
