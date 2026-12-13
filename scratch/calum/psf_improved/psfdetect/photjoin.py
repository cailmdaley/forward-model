"""Restore the photometry link of a psf-detect catalogue: positional match to the UNIONS (MegaPipe) per-tile r-band
catalogue that the round branch joins to (inputs.catalogues: /scratch/cmurray/psf_improved/inputs/catalogues for
g2c25, CFIS.<tile>.r.cat; /project/def-mjhudson/unions-wl/catalogues for p3ab400), carrying its TILE_UNIQUE_ID, the key
of the photometry and photo-z catalogues. A post-step script, not a ShapePipe step: the in-pipeline join takes the
catalogue's NUMBER and relabels the segmentation map with it (vignetmaker, uberseg), so keeping unmatched objects there
would need a new NUMBER convention through three modules; a sidecar keyed by (tile, NUMBER) changes nothing upstream.

  python photjoin.py CATDIR OUT.fits SRC [SRC ...]
    SRC = a final_cat_*.hdf5 (every tile in it) or a SExtractor FITS catalogue named <mode>-<tile>-*.fits (pilot)

Match: mutual nearest neighbours between the detection's windowed position (XWIN_WORLD, YWIN_WORLD) and the
catalogue's barycentre (ALPHA_J2000, DELTA_J2000) within R_MATCH = 0.5". Every detection is kept:
  MP_FLAG 0  matched (mutual nearest within R): MP_NUMBER, TILE_UNIQUE_ID_MP = tile_id * 10**6 + MP_NUMBER, MP_MAG_AUTO
  MP_FLAG 1  no catalogue object within R (a detection the round-filtered catalogue does not have)
  MP_FLAG 2  a catalogue object within R, but it is another detection's mutual partner (a split or a close pair)
Unmatched rows get MP_NUMBER = -1 and TILE_UNIQUE_ID_MP = -1; their own ID stays tile_id * 10**6 + NUMBER (TILE_UNIQUE_ID
in final_cat), which must not be looked up in the photometry catalogue.
"""
import sys, os, glob, re
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

R_MATCH = 0.5 / 3600
CATDIR, OUT = sys.argv[1:3]
SRCS = sys.argv[3:]


def tiles_of(src):
    if src.endswith('.hdf5'):
        import h5py
        g = h5py.File(src, 'r')['patches']; g = g[list(g.keys())[0]]
        for t in sorted(g.keys()):
            d = g[t]
            yield t, d['NUMBER'][:], d['XWIN_WORLD'][:], d['YWIN_WORLD'][:], d['MAG_AUTO'][:]
    else:
        t = re.match(r'[a-z]+-(\d{3}\.\d{3})-', os.path.basename(src)).group(1)
        d = fits.getdata(src, 1)
        yield t, d['NUMBER'], d['XWIN_WORLD'], d['YWIN_WORLD'], d['MAG_AUTO']


def join(t, num, ra, dec, cat):
    mp = np.loadtxt(cat, usecols=(0, 3, 4, 5))
    cd = np.cos(np.deg2rad(np.median(dec)))
    A = np.c_[ra * cd, dec]; B = np.c_[mp[:, 1] * cd, mp[:, 2]]
    dab, iab = cKDTree(B).query(A)
    _, iba = cKDTree(A).query(B)
    mutual = (iba[iab] == np.arange(len(A))) & (dab < R_MATCH)
    flag = np.where(mutual, 0, np.where(dab < R_MATCH, 2, 1)).astype(np.int16)
    tid = int(t.replace('.', ''))
    mpn = np.where(mutual, mp[iab, 0], -1).astype(np.int64)
    return dict(TILE=np.full(len(A), t), NUMBER=num.astype(np.int64), MP_NUMBER=mpn,
                TILE_UNIQUE_ID_MP=np.where(mutual, tid * 10**6 + mpn, -1).astype(np.int64),
                MP_SEP_ARCSEC=(dab * 3600).astype(np.float32), MP_MAG_AUTO=np.where(mutual, mp[iab, 3], np.nan).astype(np.float32),
                MP_FLAG=flag, MAG_AUTO=np.asarray(mag, dtype=np.float32)), len(mp), (np.bincount(iab[mutual], minlength=len(mp)) == 0).sum()


rows, report = [], []
for src in SRCS:
    for t, num, ra, dec, mag in tiles_of(src):
        r, nmp, mp_unmatched = join(t, num, np.asarray(ra, float), np.asarray(dec, float), f'{CATDIR}/CFIS.{t}.r.cat')
        rows.append(r)
        bins = [(-99, 22), (22, 23), (23, 24), (24, 24.5), (24.5, 25), (25, 25.5), (25.5, 99)]
        fr = {f'{lo}-{hi}': [float(np.mean(r['MP_FLAG'][(r['MAG_AUTO'] >= lo) & (r['MAG_AUTO'] < hi)] == 0)),
                             int(((r['MAG_AUTO'] >= lo) & (r['MAG_AUTO'] < hi)).sum())] for lo, hi in bins}
        report.append((os.path.basename(src), t, len(num), float(np.mean(r['MP_FLAG'] == 0)), np.bincount(r['MP_FLAG'], minlength=3).tolist(),
                       nmp, int(mp_unmatched), fr))
cols = [fits.Column(name=k, array=np.concatenate([r[k] for r in rows]),
                    format={'TILE': '7A', 'MP_FLAG': 'I', 'MP_SEP_ARCSEC': 'E', 'MP_MAG_AUTO': 'E', 'MAG_AUTO': 'E'}.get(k, 'K'))
        for k in rows[0]]
fits.BinTableHDU.from_columns(cols).writeto(OUT, overwrite=True)
for src, t, n, f, fl, nmp, mpu, fr in report:
    print(f'{src} {t}: {n} detections, matched {f:.4f}, flags 0/1/2 = {fl}; catalogue {nmp} objects, {mpu} without a partner')
    print('   matched fraction by MAG_AUTO (fraction, N):', {k: (round(v[0], 4), v[1]) for k, v in fr.items()})
