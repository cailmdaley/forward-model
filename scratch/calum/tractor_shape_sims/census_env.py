"""Does a real compact galaxy's DR10 class depend on the light around it? Red (or blue) census rows joined to
their Tractor brick's neighbours: fracflux_r (neighbours' profile-weighted flux fraction), the number of catalogue
sources within 5" and 10", and their summed r flux within 10" over the galaxy's own. If smooth extra light (an
unmodelled pedestal) pushes small galaxies to DEV, the spheroid share at fixed res should rise with these.

    python census_env.py CENSUS.parquet OUT.parquet NBRICKS
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fitsio
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary_census import fetch, TRACTOR, BRICKS

COLS = ['brickid', 'objid', 'ra', 'dec', 'flux_r', 'fracflux_r', 'fracmasked_r', 'fracin_r', 'maskbits', 'type']


def main(census, out, nbricks):
    tmp = Path(os.environ.get('SLURM_TMPDIR', '/tmp')) / 'env'
    tmp.mkdir(parents=True, exist_ok=True)
    fetch(BRICKS, tmp / 'bricks.fits.gz')
    B = fitsio.read(tmp / 'bricks.fits.gz', columns=['BRICKID', 'BRICKNAME'])
    name = dict(zip(B['BRICKID'].astype(int), [s.strip() if isinstance(s, str) else s.decode().strip() for s in B['BRICKNAME']]))
    C = pd.read_parquet(census)
    C = C[C.join_ok]
    rng = np.random.default_rng(301130)
    per = C.groupby(['north', 'brickid']).size().reset_index()
    pick = per.iloc[rng.choice(len(per), min(nbricks, len(per)), replace=False)]

    def one(row):
        reg, bid = bool(row.north), int(row.brickid)
        b = name[bid]
        f = tmp / f'tractor-{int(reg)}-{b}.fits'
        if not fetch(TRACTOR[reg].format(b3=b[:3], b=b), f):
            return None
        T = fitsio.read(f, columns=COLS)
        f.unlink()
        c = C[(C.north == reg) & (C.brickid == bid)]
        xyz = lambda ra, dec: np.c_[np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))]
        tree = cKDTree(xyz(T['ra'], T['dec']))
        idx = {o: i for i, o in enumerate(T['objid'])}
        rows = []
        for _, g in c.iterrows():
            i = idx.get(int(g.objid))
            if i is None:
                continue
            p = xyz(np.array([T['ra'][i]]), np.array([T['dec'][i]]))[0]
            n5 = [j for j in tree.query_ball_point(p, np.radians(5 / 3600)) if j != i]
            n10 = [j for j in tree.query_ball_point(p, np.radians(10 / 3600)) if j != i]
            rows.append(dict(targetid=g.targetid, fracflux_r=float(T['fracflux_r'][i]), fracmasked_r=float(T['fracmasked_r'][i]),
                             fracin_r=float(T['fracin_r'][i]), maskbits=int(T['maskbits'][i]), n5=len(n5), n10=len(n10),
                             fn10=float(np.clip(T['flux_r'][n10], 0, None).sum() / max(T['flux_r'][i], 1e-6))))
        return pd.DataFrame(rows)

    with ThreadPoolExecutor(16) as ex:
        E = pd.concat([x for x in ex.map(one, [r for _, r in pick.iterrows()]) if x is not None], ignore_index=True)
    J = C.merge(E, on='targetid')
    J.to_parquet(out, index=False)
    print('wrote', out, len(J), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
