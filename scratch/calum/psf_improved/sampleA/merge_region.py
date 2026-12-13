"""Merge the per-chunk sample A files of a chunked region into the one file stamp+A trains on (stages.sample_a).

  python merge_region.py REGION      -> REGION's sample_a file, plus a JSON listing which chunks it holds

Each exposure is selected in exactly one chunk (the first that holds it), so chunks never overlap. A partial merge
(the test chunk first) is safe for the chunks it holds: star_colour_runner matches by exposure, and a later, fuller
merge leaves those exposures' rows unchanged.
"""
import glob, json, os, sys
import numpy as np
from astropy.table import Table, vstack
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'river'))
import stages as S
R = sys.argv[1]; out = S.sample_a(R)
fs = sorted(glob.glob(f'/scratch/cmurray/psf_improved/sampleA/{R}/sampleA_c*.fits'))
T = vstack([Table.read(f) for f in fs])
assert len(np.unique(T['EXP'])) == sum(len(np.unique(Table.read(f)['EXP'])) for f in fs), 'an exposure appears in two chunks'
tmp = out + '.tmp.fits'; T.write(tmp, overwrite=True); os.replace(tmp, out)
info = dict(chunks=[os.path.basename(f) for f in fs], n_stars=len(T), n_exposures=int(len(np.unique(T['EXP']))))
json.dump(info, open(out.replace('.fits', '.json'), 'w'), indent=1); print(info)
