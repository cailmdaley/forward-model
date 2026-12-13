"""Jobs for boundary.py from the census (runs in the intrinsic_alignments venv).

LSx blue discs (EXP, or SER n < 1.5) with a good Tractor join in the 4-8.5 kpc cells (s 1-4), z bins 0-2. Per cell:
N_RAND galaxies at random (stratum 'rand', representative) and N_NEAR from the band 0 <= d_obs < 60 around the
SER margin of 25 (stratum 'near'). Every one gets a tuned Sersic truth; the first N_STRUCT of the random ones also
get twist30 and bd10 truths. side: sign of ln n for SER fits; for EXP fits drawn with the cell's fraction of n < 1
among near-boundary SER discs."""
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
from analyse import DECALS

N_RAND, N_NEAR, N_STRUCT = 40, 40, 12
C = pd.read_parquet(sys.argv[1])
C = C[C.join_ok & (C.structure == 'disc') & C.s.between(1, 4)].copy()
C['d_obs'] = C.m_ser + 25.0
fw = pd.read_csv('/scratch/cmurray/tractor_sims/analysis_v2/grid_summary.csv').groupby('brick').fwhm_r.first()
bricks = list(DECALS)
fwhm = np.array([fw[b] for b in bricks])
rng = np.random.default_rng(20261130)
jobs = []


def add(r, stratum, truth):
    e = float(np.hypot(r.SHAPE_E1, r.SHAPE_E2))
    q = round(float(np.clip((1 - e) / (1 + e), 0.15, 0.98)), 2)
    if r.TYPE == 'SER':
        side = 1 if r.SERSIC > 1 else -1
    else:
        side = -1 if rng.random() < pfrac[(r.z_bin, r.s)] else 1
    jobs.append(dict(jid=len(jobs), stratum=stratum, truth=truth, z=int(r.z_bin), s=int(r.s), targetid=int(r.targetid),
                     R=float(r.R), type_obs=r.TYPE, n_obs=float(r.SERSIC), d_obs=float(r.d_obs), north=bool(r.north),
                     brick=bricks[int(np.argmin(np.abs(fwhm - r.PSFSIZE_R)))], res=float(np.clip(r.res, 0.3, 8.0)),
                     snr=float(min(r.snr_r, 2000.0)), q=q if truth == 'ser' else None, side=side, seed=int(rng.integers(1 << 30))))


pfrac = {}
for (z, s), g in C.groupby(['z_bin', 's']):
    nb = g[(g.TYPE == 'SER') & (g.d_obs < 60)]
    pfrac[(z, s)] = float((nb.SERSIC < 1).mean()) if len(nb) else 0.5
for (z, s), g in C.groupby(['z_bin', 's']):
    rand = g.iloc[rng.choice(len(g), min(N_RAND, len(g)), replace=False)]
    near = g[(g.d_obs >= 0) & (g.d_obs < 60)]
    near = near.iloc[rng.choice(len(near), min(N_NEAR, len(near)), replace=False)]
    for i, r in enumerate(rand.itertuples()):
        add(r, 'rand', 'ser')
        if i < N_STRUCT:
            add(r, 'rand', 'twist30')
            add(r, 'rand', 'bd10')
    for r in near.itertuples():
        add(r, 'near', 'ser')
json.dump(jobs, open(sys.argv[2], 'w'))
print(len(jobs), 'jobs;', pd.Series([j['truth'] for j in jobs]).value_counts().to_dict(), 'side<1 fractions', pfrac)
