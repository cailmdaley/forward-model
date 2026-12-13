"""The size verdict with DR10's model-selection responses folded into the kernel.

Each LSx blue disc in cell (z, s) takes the v2 exp_q50 kernel times a factor f(z, s) on its no-selection response:
  sims:      f = T / F from boundary_analyse.py's random-stratum Sersic sims of that cell (catalogue response with
             selection and jumps, over the frozen-type response); s 0 takes its z bin's s 1, s 5 its s 4.
  catalogue: f = 1 + (S - S_rex) / F from the sims (jumps and the non-REX edges) + R_S of the REX edge from the
             catalogue's own DCHISQ (boundary_rex_catalogue.py, eps 0.2), which has every cell.
'x3' triples f - 1 of the catalogue version. Multiplying the kernel applies f as a response to a uniform
shear-like distortion: an upper bound for alignment, which only a shear-like (not a reorienting) alignment feels.

    DESW=... python boundary_consequence.py boundary_summary.json rex_catalogue.json grid_v2_decals.jsonl OUTDIR
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, '.')
import analyse as A

summ = json.load(open(sys.argv[1]))['ser_rand_by_cell']
rexcat = json.load(open(sys.argv[2]))['cells']
df, _ = A.load([sys.argv[3]])
out = Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
cat = pd.read_parquet('/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
szd = '/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json'


def sim_cell(z, s):
    return summ[f'z{z}_s{min(max(s, 1), 4)}']


F_sims, F_cat = {}, {}
for z in (0, 1, 2):
    for s in range(0, 6):
        v = sim_cell(z, s)
        F_sims[(z, s)] = v['f'][0]
        F_cat[(z, s)] = 1 + (v['S'][0] - v['S_rex'][0]) / v['F'][0] + rexcat[f'z{z}_s{s}']['R_S_0.2']
km = A.KernelMap(df, 'exp_q50')


def kfun(F, mult):
    def kf(gal):
        k = km(gal.res.to_numpy(), gal.snr_r.to_numpy(), gal.PSFSIZE_R.to_numpy(), A.is_north(gal.ra, gal.dec))
        f = np.array([F.get((int(z), int(min(s, 5))), 1.0) for z, s in zip(gal.z_bin, gal.s)])
        return k * (1 + mult * (f - 1))[:, None]
    return kf


def crossing(p):
    """R where the size model's piecewise-linear (in ln R) A(R) first changes sign."""
    xs, p = np.log([2.5, 4.0, 6.0, 9.0, 14.0]), np.asarray(p)
    for i in range(len(p) - 1):
        if p[i] * p[i + 1] < 0:
            return float(np.exp(xs[i] + (xs[i + 1] - xs[i]) * p[i] / (p[i] - p[i + 1])))
    return None


res = dict(f_sims={f'z{z}_s{s}': round(v, 4) for (z, s), v in sorted(F_sims.items())},
           f_catalogue={f'z{z}_s{s}': round(v, 4) for (z, s), v in sorted(F_cat.items())})
for tag, F, mult in (('baseline', F_sims, 0.0), ('sims', F_sims, 1.0), ('catalogue', F_cat, 1.0), ('catalogue_x3', F_cat, 3.0)):
    D, fits = A.consequence(df, cat, szd, out, struct='exp_q50', kfun=kfun(F, mult))
    res[tag] = {m: (round(f['chi2'], 2), f['dof']) for m, f in fits.items()}
    res[tag]['size_nodes'] = [round(x, 3) for x in fits['size']['p']]
    res[tag]['crossing_kpc'] = crossing(fits['size']['p'])
    (out / 'consequence_exp_q50.json').rename(out / f'consequence_{tag}.json')
    (out / 'consequence_cells_exp_q50.csv').rename(out / f'consequence_cells_{tag}.csv')
json.dump(res, open(out / 'boundary_consequence.json', 'w'), indent=1, default=float)
print(json.dumps(res, indent=1, default=float))
