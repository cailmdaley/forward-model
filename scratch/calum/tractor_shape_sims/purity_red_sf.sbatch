#!/bin/bash
#SBATCH -c 96
#SBATCH --mem=200G
#SBATCH -t 2:00:00
#SBATCH -o /scratch/cmurray/tractor_sims/purity_red/simsf_%j.log
# Red class make-up, star-forming pool: the blue purity sets' UVJ-SF truths that are red under the HST valley cut
# (candels_valley.py), linked into truth_sf_<set>/ with their own meta.json, placed at the red census (resumes).
set -e
cd ~/research/tractor-shape-sims
X=/scratch/cmurray/tractor_sims/purity_red
P=/scratch/cmurray/tractor_sims/purity
C=/scratch/cmurray/tractor_sims/boundary/census_red.parquet
PY=~/intrinsic_alignments/.venv/bin/python
for s in all L0 L1 L2; do
  D=$X/truth_sf_$s
  if [ ! -f $D/meta.json ]; then
    mkdir -p $D
    $PY -c "
import json, numpy as np, os
V = json.load(open('$X/valley/valley.json'))
M = [m for m in json.load(open('$P/truth_$s/meta.json')) if -2.5 * np.log10(m['col']['g']) > V[str(m['zbin'])]['cut']]
for m in M:
    os.symlink('$P/truth_$s/%d.npz' % m['ident'], '$D/%d.npz' % m['ident'])
json.dump(M, open('$D/meta.json', 'w'), indent=1)
print('$s', len(M), 'red SF truths')"
  fi
  [ -f $X/jobs_sf_$s.json ] || K=${K:-32} $PY purity_sample.py $C $D $X/jobs_sf_$s.json
  ./apptainer.sh purity.py --truth $D --jobs $X/jobs_sf_$s.json --out $X/sims_sf_$s.jsonl --procs ${PROCS:-94} 2>&1 | grep -v -E "Saturmap|Satmap|RuntimeWarning|np.exp"
done
