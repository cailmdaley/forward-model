"""Do the shape catalogues keep stars? Match each branch's reserve stars to its final_cat and report ngmix T/T_PSF."""
import sys, glob, numpy as np, h5py
from scipy.spatial import cKDTree
C = '/scratch/cmurray/psf_improved/cache/campaign'
for k in ('ee368461373a', '5f99f071450b'):
    f = h5py.File(glob.glob(f'{C}/{k}/products/final_cat_*.hdf5')[0], 'r'); g = f['patches'][list(f['patches'])[0]]
    cols = ['XWIN_WORLD', 'YWIN_WORLD', 'NGMIX_T_NOSHEAR', 'NGMIX_T_PSF_ORIG_NOSHEAR', 'NGMIX_FLAGS_NOSHEAR', 'NGMIX_MCAL_FLAGS', 'MAG_AUTO', 'FLAGS']
    o = {c: np.concatenate([g[t][c] for t in sorted(g)]) for c in cols}
    print(k, 'final_cat rows', len(o['MAG_AUTO']), 'other cols sample:', [c for c in g[sorted(g)[0]].dtype.names if 'SPREAD' in c or 'CLASS' in c or 'STAR' in c][:10])
    s = h5py.File(glob.glob(f'{C}/{k}/products/full_starcat_*.hdf5')[0], 'r')['exposures']
    d = np.concatenate([s[e][:] for e in sorted(s)])
    ra, dec = d['RA'], d['DEC']
    def xyz(a, b):
        a, b = np.radians(a), np.radians(b); return np.c_[np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)]
    t = cKDTree(xyz(o['XWIN_WORLD'], o['YWIN_WORLD']))
    dd, ii = t.query(xyz(ra, dec)); ok = dd < np.radians(1 / 3600)
    print(' reserve star rows', len(ra), 'matched within 1 arcsec', ok.mean())
    _, u = np.unique(ii[ok], return_index=True); j = ii[ok][u]
    T, Tp, fl = o['NGMIX_T_NOSHEAR'][j], o['NGMIX_T_PSF_ORIG_NOSHEAR'][j], o['NGMIX_FLAGS_NOSHEAR'][j]
    gd = (fl == 0) & np.isfinite(T) & (Tp > 0)
    print(' unique matched objects', len(j), 'ngmix ok', gd.mean(), 'T/Tp median %.4f mean %.4f sd %.4f' % (np.median(T[gd] / Tp[gd]), np.mean(T[gd] / Tp[gd]), np.std(T[gd] / Tp[gd])))
    print(' mag quantiles', np.quantile(o['MAG_AUTO'][j], [.05, .5, .95]))
