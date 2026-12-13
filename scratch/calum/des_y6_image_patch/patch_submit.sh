#!/bin/bash
# usage: ./patch_submit.sh FIRST COUNT [K=6]
#   Submit stage_tile + run_tile for tiles FIRST..FIRST+COUNT-1 of patch/tiles.txt (0-based).
#   Tile i's run waits for its stage (afterok); tile i's stage waits for tile i-K's run (afterany),
#   so at most K staged tars (13-19 GB each, one file each) sit on /project at once.
#   Tiles already done (patch/tiles/TILE/qa.tar) are skipped. Job ids go to patch/jobs.tsv.
set -eo pipefail
D=/project/6001537/cmurray/des_y6_redo/image_patch
cd $D
FIRST=$1; COUNT=$2; K=${3:-6}
mapfile -t TILES < <(sed -n "$((FIRST + 1)),$((FIRST + COUNT))p" patch/tiles.txt)
runs=()
for T in "${TILES[@]}"; do
  if [ -f patch/tiles/$T/qa.tar ]; then echo "$T done, skipped"; continue; fi
  dep=""
  n=${#runs[@]}
  [ $n -ge $K ] && dep="--dependency=afterany:${runs[$((n - K))]}"
  s=$(~/bin/sbatch-fair --parsable $dep stage_tile.sbatch $T 2>/dev/null)
  r=$(~/bin/sbatch-fair --parsable --dependency=afterok:$s run_tile.sbatch $T 2>/dev/null)
  [ -n "$s" ] && [ -n "$r" ] || { echo "submission failed for $T"; exit 1; }
  runs+=($r)
  printf "%s\t%s\t%s\t%s\n" "$T" "$s" "$r" "$(date -Is)" | tee -a patch/jobs.tsv
done
