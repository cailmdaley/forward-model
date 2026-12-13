"""The size verdict with the REX edge measured from both sides (rex_analyse.py), beside boundary_consequence.py's.

Each LSx blue disc in cell (z, s) takes the v2 exp_q50 kernel times a factor on its no-selection response:
  hst:        f = T / F of rex_analyse.py (four-band CANDELS truths drawn to match the census class, both sides of
              the edge populated, jumps and disc-side exits included);
  cat2:       boundary_consequence.py's 'catalogue' factor (Sersic-sim jumps + one-sided census R_S) with R_S from
              the two-sided census density instead.
The Sersic-sim jump term of s 0 is s 1's, of s 5 is s 4's (those sims covered s 1-4 only).
'x3' triples f - 1 of hst. As in boundary_consequence.py, this is an upper bound for alignment.

    DESW=... python rex_consequence.py rex_summary.json boundary_summary.json grid_v2_decals.jsonl OUTDIR
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
import analyse as A

rex = json.load(open(sys.argv[1]))
bsum = json.load(open(sys.argv[2]))['ser_rand_by_cell']
df, _ = A.load([sys.argv[3]])
out = Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
cat = pd.read_parquet('/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
szd = '/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json'


def cell(z, s):
    return rex['cells'].get(f'z{z}_s{s}')


F = {'hst': {}, 'cat2': {}}
for z in (0, 1, 2):
    for s in range(0, 6):
        c = cell(z, s)
        if c is None:  # too few disc jobs: the z bin's pooled value
            c = dict(f=rex[f'pooled_z{z}']['f'])
        v = bsum[f'z{z}_s{min(max(s, 1), 4)}']
        jumps = (v['S'][0] - v['S_rex'][0]) / v['F'][0]
        F['hst'][(z, s)] = c['f'][0]
        F['cat2'][(z, s)] = 1 + jumps + rex['catalogue'][f'z{z}_s{s}']['R_S_two_sided']
km = A.KernelMap(df, 'exp_q50')


def kfun(Fz, mult):
    def kf(gal):
        k = km(gal.res.to_numpy(), gal.snr_r.to_numpy(), gal.PSFSIZE_R.to_numpy(), A.is_north(gal.ra, gal.dec))
        f = np.array([Fz.get((int(z), int(min(s, 5))), 1.0) for z, s in zip(gal.z_bin, gal.s)])
        return k * (1 + mult * (f - 1))[:, None]
    return kf


def crossing(p):
    xs, p = np.log([2.5, 4.0, 6.0, 9.0, 14.0]), np.asarray(p)
    for i in range(len(p) - 1):
        if p[i] * p[i + 1] < 0:
            return float(np.exp(xs[i] + (xs[i + 1] - xs[i]) * p[i] / (p[i] - p[i + 1])))
    return None


res = {k: {f'z{z}_s{s}': round(v, 4) for (z, s), v in sorted(d.items())} for k, d in F.items()}
for tag, Fz, mult in (('baseline', F['hst'], 0.0), ('hst', F['hst'], 1.0), ('cat2', F['cat2'], 1.0), ('hst_x3', F['hst'], 3.0)):
    D, fits = A.consequence(df, cat, szd, out, struct='exp_q50', kfun=kfun(Fz, mult))
    res[tag] = {m: (round(f['chi2'], 2), f['dof']) for m, f in fits.items()}
    res[tag]['size_nodes'] = [round(x, 3) for x in fits['size']['p']]
    res[tag]['crossing_kpc'] = crossing(fits['size']['p'])
    (out / 'consequence_exp_q50.json').rename(out / f'consequence_{tag}.json')
    (out / 'consequence_cells_exp_q50.csv').rename(out / f'consequence_cells_{tag}.csv')
json.dump(res, open(out / 'rex_consequence.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
