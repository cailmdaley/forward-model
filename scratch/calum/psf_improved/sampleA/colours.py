"""Observed g-i, g-r and r-i (GAaP, not dereddened: a PSF sees the reddened SED, as DES's Gold PSF_MAG_APER_8) for every object
of UNIONS v2.0.0's comprehensive catalogue (Cail's, read only) within 0.9 deg of the exposures in gaia.npz.
Both bands' GAaP flags 0. Also the dereddened colour, for comparison.
  python colours.py GAIA.npz OUT.npz NPROC [MAG_AUTO_MAX=23.5]   (24.7 covers the galaxy selection)"""
import sys, glob, numpy as np
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from multiprocessing import Pool
D = '/project/6001537/cdaley/unions/data/v2.x/v2.0.0/catalogs/comprehensive/dataset/Norder=5/Dir=0'
G = np.load(sys.argv[1]); MAGMAX = float(sys.argv[4]) if len(sys.argv) > 4 else 23.5
ex = G['exp']; u = np.unique(ex)
def xyz(a, d):
    a, d = np.radians(a), np.radians(d); return np.c_[np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), np.sin(d)]
cen = np.array([np.mean(xyz(G['ra'][ex == e], G['dec'][ex == e]), 0) for e in u]); cen /= np.linalg.norm(cen, axis=1)[:, None]
tree = cKDTree(cen); R = 2 * np.sin(np.radians(0.9) / 2)
COL = ['XWIN_WORLD', 'YWIN_WORLD', 'MAG_AUTO', 'MAG_GAAP_g', 'MAG_GAAP_r', 'MAG_GAAP_i', 'FLAG_GAAP_g', 'FLAG_GAAP_r', 'FLAG_GAAP_i',
       'EXTINCTION_g', 'EXTINCTION_i']
def one(p):
    try:
        t = pq.read_table(p, columns=COL, filters=[('MAG_AUTO', '<', MAGMAX)])
    except Exception as e:
        return None
    c = {k: np.asarray(t[k]).astype(float) for k in COL}
    ok = (np.abs(c['MAG_GAAP_g']) < 90) & (np.abs(c['MAG_GAAP_i']) < 90) & (c['FLAG_GAAP_g'] == 0) & (c['FLAG_GAAP_i'] == 0)
    gr_ok = (np.abs(c['MAG_GAAP_r']) < 90) & (c['FLAG_GAAP_r'] == 0)
    if not ok.any(): return None
    X = xyz(c['XWIN_WORLD'][ok], c['YWIN_WORLD'][ok])
    near = tree.query(X, distance_upper_bound=R)[0] < np.inf
    if not near.any(): return None
    f = lambda k: c[k][ok][near]
    rr = np.where(gr_ok, c['MAG_GAAP_r'], np.nan)[ok][near]          # r GAaP, NaN where flagged
    return (f('XWIN_WORLD'), f('YWIN_WORLD'), f('MAG_GAAP_g') - f('MAG_GAAP_i'),
            f('MAG_GAAP_g') - f('EXTINCTION_g') - f('MAG_GAAP_i') + f('EXTINCTION_i'), f('MAG_GAAP_g') - rr, rr - f('MAG_GAAP_i'))
files = sorted(glob.glob(f'{D}/Npix=*.parquet'))
parts = []
with Pool(int(sys.argv[3])) as pool:
    for r in pool.imap_unordered(one, files, chunksize=4):
        if r is not None: parts.append(r)
ra, dec, gi, gid, gr, ri = (np.concatenate([p[i] for p in parts]) for i in range(6))
np.savez(sys.argv[2], RA=ra, DEC=dec, gi=gi.astype(np.float32), gi_dered=gid.astype(np.float32), gr=gr.astype(np.float32), ri=ri.astype(np.float32))
print(len(ra), 'objects with g-i near', len(u), 'exposures; median g-i', np.median(gi))
