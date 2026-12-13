"""How DR10 types real stars it fits freely: a direct test of how well the PsfEx model matches the real PSF.

legacypipe DR10.0.1 fixes Gaia sources with G <= 18 as point sources (reference.py: gaia.pointsource = G <= 18);
fainter ones go through one_blob's model selection like any galaxy. If the PsfEx model were the true PSF, as it is
in the sims, a star at the S/N of the LSx census would be typed PSF essentially always. The share typed REX, DEV,
EXP or SER, and its DCHISQ margin over PSF, measure the mismatch the sims lack.

Stars: Gaia (ref_cat G*), 18 < G < 21, parallax or proper motion significant at > 5 sigma (no galaxy has either),
astrometric excess noise < 1 mas, brick_primary, no maskbits, fracflux_r < 0.05 (not blended). Bricks: the three the
sims are placed in, then NBRICKS random DR10-south bricks of the red census. Fetched inside the job and deleted.

    python star_census.py OUT.parquet NBRICKS
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fitsio
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boundary_census import fetch, TRACTOR, BRICKS

SIM_BRICKS = ['0090p262', '0267p062', '2188p217']
COLS = ['brickid', 'objid', 'ra', 'dec', 'type', 'ref_cat', 'gaia_phot_g_mean_mag', 'parallax', 'parallax_ivar',
        'pmra', 'pmra_ivar', 'pmdec', 'pmdec_ivar', 'gaia_astrometric_excess_noise', 'brick_primary', 'maskbits',
        'fracflux_r', 'flux_g', 'flux_r', 'flux_z', 'flux_ivar_r', 'shape_r', 'shape_e1', 'shape_e2', 'sersic',
        'dchisq', 'psfsize_r', 'nobs_r']


def main(out, nbricks):
    t0 = time.time()
    tmp = Path(os.environ.get('SLURM_TMPDIR', '/tmp')) / 'stars'
    tmp.mkdir(parents=True, exist_ok=True)
    fetch(BRICKS, tmp / 'bricks.fits.gz')
    B = fitsio.read(tmp / 'bricks.fits.gz', columns=['BRICKID', 'BRICKNAME'])
    name = dict(zip(B['BRICKID'].astype(int), [s.strip() if isinstance(s, str) else s.decode().strip() for s in B['BRICKNAME']]))
    C = pd.read_parquet('/scratch/cmurray/tractor_sims/boundary/census_red.parquet', columns=['brickid', 'north'])
    south = np.unique(C.brickid[~C.north])
    rng = np.random.default_rng(20261130)
    chosen = SIM_BRICKS + [name[int(b)] for b in rng.choice(south, nbricks, replace=False)]

    def one(b):
        f = tmp / f'tractor-{b}.fits'
        if not fetch(TRACTOR[False].format(b3=b[:3], b=b), f):
            return None
        T = fitsio.read(f, columns=COLS)
        f.unlink()
        dec = lambda a: np.array([s.strip() if isinstance(s, str) else s.decode().strip() for s in a])
        ref = dec(T['ref_cat'])
        snr = lambda v, iv: np.abs(v) * np.sqrt(np.clip(iv, 0, None))
        pm = np.hypot(snr(T['pmra'], T['pmra_ivar']), snr(T['pmdec'], T['pmdec_ivar']))
        G = T['gaia_phot_g_mean_mag']
        star = (np.char.startswith(ref.astype(str), 'G') & (G > 18) & (G < 21) &
                ((snr(T['parallax'], T['parallax_ivar']) > 5) | (pm > 5)) &
                (T['gaia_astrometric_excess_noise'] < 1) & T['brick_primary'] & (T['maskbits'] == 0) &
                (T['fracflux_r'] < 0.05))
        T = T[star]
        d = pd.DataFrame({k: T[k].astype(float) for k in COLS if k not in ('type', 'ref_cat', 'dchisq', 'brick_primary')})
        d['type'] = dec(T['type'])
        d['brick'] = b
        d['snr_r'] = T['flux_r'] * np.sqrt(np.clip(T['flux_ivar_r'], 0, None))
        for i, k in enumerate(('d_psf', 'd_rex', 'd_dev', 'd_exp', 'd_ser')):
            d[k] = np.asarray(T['dchisq'], float)[:, i]
        return d

    with ThreadPoolExecutor(16) as ex:
        S = pd.concat([x for x in ex.map(one, chosen) if x is not None], ignore_index=True)
    S['sim_brick'] = S.brick.isin(SIM_BRICKS)
    S.to_parquet(out, index=False)
    print('wrote', out, len(S), 'stars from', S.brick.nunique(), 'bricks', f'{time.time() - t0:.0f} s', flush=True)
    print(pd.crosstab(pd.cut(S.snr_r, [0, 30, 60, 120, 300, 1000, 1e6]), S.type, normalize='index').round(3))


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
