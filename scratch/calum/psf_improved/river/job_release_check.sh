#!/bin/bash
cd /project/6001537/cmurray/psf_improved/river
( source /cvmfs/soft.computecanada.ca/config/profile/bash.sh; module load StdEnv/2023 gcc python/3.12 arrow/17.0.0; python3 release_check.py release ../out/mouth/g2c25_release.json ) || exit 1
source /project/6001537/cmurray/unions_shear_systematics/psffix/env.sh
python release_check.py river ../out/mouth/g2c25_release.json ../out/mouth/g2c25_vs_release.json
