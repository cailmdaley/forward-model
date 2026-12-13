"""How close LSx blue galaxies sit to DR10's EXP/SER model boundary, from the Tractor catalogues' own DCHISQ.

legacypipe DR10.0.1 _select_model (oneblob.py:2394-2483, read in the container): once EXP or DEV beats PSF/REX,
the better of the two is kept (exp if d_exp > d_dev), and SER replaces it when
    d_ser - d_{exp|dev} >= 25        (sermargin, a fixed chi2 margin, not fractional).
So m_ser = d_ser - max(d_exp, d_dev) - 25 is each galaxy's signed distance from the boundary (SER if m_ser >= 0).
The LSx 'disc' class is EXP, or SER with n < 1.5; a SER disc can also leave the class through n = 1.5.

Sample: LSx blue galaxies with shapes in z bins 0-2 and R = SHAPE_R in kpc in 4-10.5 (the size cells), all
structures, in a random set of bricks with north and south in the sample's proportion, joined to the DR9-north /
DR10-south Tractor catalogues on (brickid, objid). Bricks are fetched inside the job and deleted.
Runs in ~/spherex-allsky/env.sh (fitsio). KEEP_REX=1 also keeps blue REX objects (R from their SHAPE_R), and
SMIN=0 adds R < 4 kpc; SMAX=6 adds R > 10.5 kpc. COLOUR=red takes red galaxies instead of blue.

    python boundary_census.py OUT.parquet NBRICKS
"""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fitsio
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyse import r_kpc, R_EDGES, is_north

L11 = '/scratch/cmurray/ia_l11'
PORTAL = 'https://portal.nersc.gov/cfs/cosmo/data/legacysurvey'
TRACTOR = {True: PORTAL + '/dr9/north/tractor/{b3}/tractor-{b}.fits', False: PORTAL + '/dr10/south/tractor/{b3}/tractor-{b}.fits'}
BRICKS = PORTAL + '/dr9/survey-bricks.fits.gz'
COLS = ['brickid', 'objid', 'type', 'sersic', 'dchisq', 'shape_r', 'shape_e1', 'shape_e2', 'flux_r', 'flux_ivar_r']


def fetch(url, dest, tries=4):
    err = None
    for i in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return True
        except Exception as e:  # noqa: BLE001  portal hiccups: retry, then record the brick as missing
            err = e
            time.sleep(5 * (i + 1))
    print('failed', url, err, flush=True)
    return False


def main(out, nbricks):
    t0 = time.time()
    tmp = Path(os.environ.get('SLURM_TMPDIR', '/tmp')) / 'census'
    tmp.mkdir(parents=True, exist_ok=True)
    cat = pq.read_table(f'{L11}/shape_catalogue.parquet', columns=['targetid', 'ra', 'dec', 'z_est', 'z_bin', 'TYPE', 'SERSIC',
                        'SHAPE_R', 'SHAPE_E1', 'SHAPE_E2', 'PSFSIZE_R']).to_pandas()
    L = pq.read_table(f'{L11}/samples/labels.parquet', columns=['targetid', 'structure', 'res', 'snr_r', 'has_shape']).to_pandas()
    assert (L.targetid.to_numpy() == cat.targetid.to_numpy()).all()
    for c in ('structure', 'res', 'snr_r', 'has_shape'):
        cat[c] = L[c].to_numpy()
    cat['colour_tilt'] = pq.read_table(f'{L11}/meas/colour_tilt.parquet', columns=['colour_tilt']).column(0).to_pandas().astype(str).to_numpy()
    del L
    keep = cat.has_shape.astype(bool)
    if os.environ.get('KEEP_REX'):  # REX objects too (no shape, outside the sample): the other side of the REX edge
        keep |= cat.TYPE.astype(str) == 'REX'
    cat = cat[(cat.colour_tilt == os.environ.get('COLOUR', 'blue')) & keep & cat.z_bin.isin([0, 1, 2])].copy()
    cat['R'] = r_kpc(cat.SHAPE_R, cat.z_est)
    cat['s'] = np.digitize(cat.R, R_EDGES)
    smin = int(os.environ.get('SMIN', 1))  # 0 adds R < 4 kpc
    smax = int(os.environ.get('SMAX', 5))  # 6 keeps R > 10.5 kpc (purity: the large range's tail)
    cat = cat[(cat.s >= smin) & (cat.s <= smax)].reset_index(drop=True)
    cat['structure'] = cat.structure.astype(str)
    cat['TYPE'] = cat.TYPE.astype(str)
    tid = cat.targetid.to_numpy()
    cat['brickid'] = (tid >> 22) & ((1 << 20) - 1)
    cat['objid'] = tid & ((1 << 22) - 1)
    cat['north'] = is_north(cat.ra.to_numpy(), cat.dec.to_numpy())
    print(len(cat), os.environ.get('COLOUR', 'blue'), 'galaxies in the size cells;', f'{cat.north.mean():.3f} north', flush=True)

    fetch(BRICKS, tmp / 'bricks.fits.gz')
    B = fitsio.read(tmp / 'bricks.fits.gz', columns=['BRICKID', 'BRICKNAME'])
    name = dict(zip(B['BRICKID'].astype(int), [s.strip() if isinstance(s, str) else s.decode().strip() for s in B['BRICKNAME']]))
    per = cat.groupby(['north', 'brickid']).size().rename('n').reset_index()
    rng = np.random.default_rng(20261129)
    fn = float(cat.north.mean())
    chosen = []
    for reg, nb in ((True, int(round(nbricks * fn))), (False, nbricks - int(round(nbricks * fn)))):
        p = per[per.north == reg]
        chosen += [(reg, int(b)) for b in rng.choice(p.brickid.to_numpy(), min(nb, len(p)), replace=False)]

    def one(rb):
        reg, bid = rb
        b = name[bid]
        f = tmp / f'tractor-{int(reg)}-{b}.fits'
        if not fetch(TRACTOR[reg].format(b3=b[:3], b=b), f):
            return None
        T = fitsio.read(f, columns=COLS)
        f.unlink()
        d = pd.DataFrame(dict(brickid=T['brickid'].astype(int), objid=T['objid'].astype(int),
                              tr_type=[s.strip() if isinstance(s, str) else s.decode().strip() for s in T['type']],
                              tr_sersic=T['sersic'], tr_shape_r=T['shape_r'], tr_e1=T['shape_e1'], tr_e2=T['shape_e2'],
                              tr_snr_r=T['flux_r'] * np.sqrt(np.clip(T['flux_ivar_r'], 0, None))))
        dch = np.asarray(T['dchisq'], float)
        for i, k in enumerate(('d_psf', 'd_rex', 'd_dev', 'd_exp', 'd_ser')):
            d[k] = dch[:, i]
        d['north'] = reg
        return d

    with ThreadPoolExecutor(16) as ex:
        tr = [x for x in ex.map(one, chosen) if x is not None]
    tr = pd.concat(tr, ignore_index=True)
    sub = cat[cat.brickid.isin([b for _, b in chosen])]
    J = sub.merge(tr, on=['north', 'brickid', 'objid'], how='inner')
    print(f'bricks {len(chosen)} requested, {tr.brickid.nunique()} read; rows in bricks {len(sub)}, joined {len(J)}', flush=True)
    # the join is right only if the Tractor row is the catalogue's own
    ok = (J.tr_type == J.TYPE) & np.isclose(J.tr_shape_r, J.SHAPE_R, rtol=1e-4)
    print(f'type and shape_r agree for {ok.mean():.4f}', flush=True)
    J['join_ok'] = ok
    J['m_ser'] = J.d_ser - np.maximum(J.d_exp, J.d_dev) - 25.0
    J.to_parquet(out, index=False)
    print('wrote', out, len(J), f'{time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
