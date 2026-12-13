"""Jobs for rex_edge.py from the REX census (boundary_census.py with KEEP_REX=1 SMIN=0; intrinsic_alignments venv).

Two classes of LSx blue galaxy with a good Tractor join, per z bin 0-2 and size cell s 0-5 (R from SHAPE_R):
  'rex'   TYPE REX: outside the shape sample (e = 0);
  'disc'  the LSx disc class (structure 'disc': EXP, or SER n < 1.5).
Per cell N_REX and N_DISC galaxies at random, each with its res, r-band S/N and seeing (nearest DECaLS brick).
Also writes the census counts per cell (all blue REX and disc objects joined), for the population weights.

    python rex_sample.py census_rex.parquet jobs.json counts.json
"""
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
from analyse import DECALS

N_REX, N_DISC = 320, 200
C = pd.read_parquet(sys.argv[1])
C = C[C.join_ok & C.s.between(0, 5)].copy()
C['cls'] = np.where(C.TYPE == 'REX', 'rex', np.where(C.structure == 'disc', 'disc', 'other'))
C = C[C.cls != 'other']
fw = pd.read_csv('/scratch/cmurray/tractor_sims/analysis_v2/grid_summary.csv').groupby('brick').fwhm_r.first()
bricks = list(DECALS)
fwhm = np.array([fw[b] for b in bricks])
rng = np.random.default_rng(20261201)
jobs, counts = [], {}
for (z, s), g in C.groupby(['z_bin', 's']):
    counts[f'z{z}_s{s}'] = {k: int((g.cls == k).sum()) for k in ('rex', 'disc')}
    for cls, n in (('rex', N_REX), ('disc', N_DISC)):
        h = g[g.cls == cls]
        h = h[np.isfinite(h.res) & np.isfinite(h.snr_r) & (h.snr_r > 0)]
        for r in h.iloc[rng.choice(len(h), min(n, len(h)), replace=False)].itertuples():
            jobs.append(dict(jid=len(jobs), cls=cls, z=int(z), s=int(s), targetid=int(r.targetid), R=float(r.R),
                             type_obs=r.TYPE, north=bool(r.north), res_obs=float(r.res), snr_obs=float(r.snr_r),
                             brick=bricks[int(np.argmin(np.abs(fwhm - r.PSFSIZE_R)))],
                             res=float(np.clip(r.res, 0.3, 8.0)), snr=float(min(r.snr_r, 2000.0)),
                             seed=int(rng.integers(1 << 30))))
json.dump(jobs, open(sys.argv[2], 'w'))
json.dump(counts, open(sys.argv[3], 'w'), indent=1)
J = pd.DataFrame(jobs)
print(len(jobs), 'jobs'); print(J.groupby(['cls', 'z']).size().unstack())
print(pd.DataFrame(counts).T)
print('res of REX jobs (16/50/84):', np.percentile(J[J.cls == 'rex'].res, [16, 50, 84]).round(2),
      'snr:', np.percentile(J[J.cls == 'rex'].snr, [16, 50, 84]).round(0))
