"""Jobs for purity.py: every CANDELS star-forming truth placed at the res, S/N and seeing of LSx blue galaxies like it.

Truths (prep_candels.py, all morphologies, no Sersic cut) carry van der Wel et al. (2012) F160W GALFIT n, q and r_e,
joined here by 3D-HST id (FLAG <= 1 kept). For each truth, census galaxies (boundary_census.py KEEP_REX=1 SMIN=0: every
blue LSx object with a shape, and REX, in 1000 random bricks) of its z bin whose catalogue size R (kpc) is within
DLNR of the truth's GALFIT semi-major r_e and whose logmass is within DLM of its M*, all classes; K of them at random
(with replacement) give K jobs with that galaxy's res, r-band S/N and nearest-seeing DECaLS brick. Conditioning on
size and mass but not on the observed class keeps the class mix the HST one; the LSx size-mass weights are applied
in purity_analyse.py.

    python purity_sample.py census_rex.parquet truth_dir jobs.json
    K=48 EXCLUDE=truth_all/meta.json python purity_sample.py census_rex.parquet truth_L0 jobs_L0.json
"""
import json, sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from astropy.cosmology import Planck18
sys.path.insert(0, '.')
from analyse import DECALS

import os
K, DLNR, DLM = int(os.environ.get('K', 24)), 0.2, 0.3
GF = '/scratch/cmurray/tractor_sims/candels/galfit/{f}/{f}_3dhst.v4.1_f160w.galfit'
L11 = '/scratch/cmurray/ia_l11'


def galfit(field):
    G = pd.read_csv(GF.format(f=field), sep=r'\s+', comment='#', header=None,
                    names='id ra dec flag mag dmag re dre n dn q dq pa dpa sn'.split())
    return G.set_index('id')


def main(census, truth, out):
    C = pd.read_parquet(census)
    C = C[C.join_ok & np.isfinite(C.res) & (C.snr_r > 0)].copy()
    S = pq.read_table(f'{L11}/samples/labels.parquet', columns=['targetid', 'logM']).to_pandas().rename(columns={'logM': 'logmass'})
    C = C.merge(S, on='targetid', how='left')
    C = C[np.isfinite(C.logmass)].reset_index(drop=True)
    C['cls'] = np.where(C.TYPE == 'REX', 'rex', C.structure)
    print(len(C), 'census rows; classes', C.cls.value_counts().to_dict(), flush=True)
    meta = json.load(open(f'{truth}/meta.json'))
    G = {f: galfit(f) for f in ('cosmos', 'uds', 'aegis')}
    fw = pd.read_csv('/scratch/cmurray/tractor_sims/analysis_v2/grid_summary.csv').groupby('brick').fwhm_r.first()
    bricks = list(DECALS)
    fwhm = np.array([fw[b] for b in bricks])
    rng = np.random.default_rng(20261130)
    jobs, tmeta, nwide, nout = [], [], 0, 0
    excl = set()
    for x in filter(None, os.environ.get('EXCLUDE', '').split(',')):  # meta.json of earlier sets: same galaxy, same bin
        excl |= {(e['field'], e['hst_id'], e['zbin']) for e in json.load(open(x))}
    for m in meta:
        if (m['field'], m['hst_id'], m['zbin']) in excl:
            continue
        g = G[m['field'].lower()]
        if m['hst_id'] not in g.index:
            continue
        r = g.loc[m['hst_id']]
        if r.flag > 1 or not r.re > 0:
            continue
        kpc = Planck18.angular_diameter_distance(m['z_C']).value * 1e3 / 206265
        Rt = float(r.re * kpc)
        m.update(gf_n=float(r.n), gf_q=float(r.q), gf_re_kpc=Rt, gf_flag=int(r.flag), gf_pa=float(r.pa))
        h = C[(C.z_bin == m['zbin'])]
        for w in (1, 2, 4):
            sel = h[(np.abs(np.log(h.R / Rt)) < w * DLNR) & (np.abs(h.logmass - m['logM']) < w * DLM)]
            if len(sel) >= 20:
                break
        if len(sel) == 0:  # no LSx blue galaxy like it: zero weight in the analysis anyway
            nout += 1
            continue
        tmeta.append(m)
        nwide += w > 1
        for c in sel.iloc[rng.integers(len(sel), size=K)].itertuples():
            jobs.append(dict(jid=len(jobs), ident=m['ident'], z=int(m['zbin']), targetid=int(c.targetid), cls_obs=c.cls,
                             R_obs=float(c.R), logmass_obs=float(c.logmass), res_obs=float(c.res), snr_obs=float(c.snr_r),
                             north=bool(c.north), brick=bricks[int(np.argmin(np.abs(fwhm - c.PSFSIZE_R)))],
                             res=float(np.clip(c.res, 0.3, 8.0)), snr=float(min(c.snr_r, 2000.0)), match_widen=w,
                             seed=int(rng.integers(1 << 30))))
    json.dump(jobs, open(out, 'w'))
    json.dump(tmeta, open(f'{truth}/meta_galfit.json', 'w'), indent=1)
    T = pd.DataFrame(tmeta)
    print(len(tmeta), 'truths with GALFIT', len(meta) - len(tmeta), 'dropped;', nwide, 'needed a wider match;', nout, 'outside the LSx population;', len(jobs), 'jobs')
    print(T.groupby('zbin').agg(n=('ident', 'size'), n_gt2=('gf_n', lambda x: (x > 2).mean()), q=('gf_q', 'median'),
                                re=('gf_re_kpc', 'median'), logM=('logM', 'median')))


if __name__ == '__main__':
    main(*sys.argv[1:4])
