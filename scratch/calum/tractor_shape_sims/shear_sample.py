"""Sample LSx blue discs for the shear-response sims (runs in the intrinsic_alignments venv).
Writes a JSON list of jobs: the galaxy's own res, S/N, seeing (-> nearest DECaLS brick) and axis ratio."""
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
from analyse import r_kpc, R_EDGES, DECALS

N_PER_CELL = int(sys.argv[2]) if len(sys.argv) > 2 else 60
cat = pd.read_parquet('/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
gal = cat[(cat.colour_tilt == 'blue') & cat.has_shape.astype(bool) & (cat.structure == 'disc') & cat.z_bin.isin([0, 1, 2])].copy()
gal['R'] = r_kpc(gal.SHAPE_R, gal.z_est)
gal['s'] = np.digitize(gal.R, R_EDGES)
gal = gal[np.isfinite(gal.res) & (gal.res > 0) & np.isfinite(gal.snr_r) & (gal.snr_r > 0)]
# seeing of each DECaLS brick (r, inverse-variance weighted), from the second grid
fw = pd.read_csv('/scratch/cmurray/tractor_sims/analysis_v2/grid_summary.csv').groupby('brick').fwhm_r.first()
bricks = list(DECALS)
fwhm = np.array([fw[b] for b in bricks])
rng = np.random.default_rng(20261129)
jobs = []
for z in (0, 1, 2):
    for s in (1, 2):  # the adisc cells either side of the crossing: R_e 4-5 and 5-6 kpc
        g = gal[(gal.z_bin == z) & (gal.s == s)]
        pick = g.iloc[rng.choice(len(g), N_PER_CELL, replace=False)]
        for r in pick.itertuples():
            e = float(np.hypot(r.SHAPE_E1, r.SHAPE_E2))
            q = round(float(np.clip((1 - e) / (1 + e), 0.15, 0.98)), 2)
            jobs.append(dict(z=z, s=s, targetid=int(r.targetid), R=float(r.R), brick=bricks[int(np.argmin(np.abs(fwhm - r.PSFSIZE_R)))],
                             res=float(np.clip(r.res, 0.3, 8.0)), snr=float(min(r.snr_r, 2000.0)), q=q, seed=int(rng.integers(1 << 30))))
json.dump(jobs, open(sys.argv[1], 'w'))
print(len(jobs), 'jobs')
