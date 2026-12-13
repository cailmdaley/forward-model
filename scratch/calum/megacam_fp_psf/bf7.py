"""Atmospheric anisotropy averages down with exposure time (Heymans+ 2012, arXiv:1110.4913: negligible beyond ~180 s on MegaCam).
Does the per-exposure e*T offset's noise-free variance fall with exposure time? Ordinary seeing (FWHM >= 0.6"), split halves,
night-bootstrap errors, in exposure-time bins; also restricted to the residual after the exposure's PSF ellipticity is regressed out.
  python bf7.py"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz'); mc = np.load('out/modecoef.npz')
exp = z['exp'].astype(np.int64); q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp')); del z
sT = Tp/(1 - dT); dM1 = (q1 + p1)*sT - p1*Tp; dM2 = (q2 + p2)*sT - p2*Tp
good = np.isfinite(dM1) & np.isfinite(dM2) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
ne = st['fwhm'].size; h = np.random.default_rng(5).integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
E1, E2 = em(p1, good)[0], em(p2, good)[0]
t = st['texp']; night = mc['night']; rng = np.random.default_rng(3)
bins = [(0, 105), (105, 140), (140, 200), (200, 400)]
for nm, v in (('dM1', dM1), ('dM2', dM2)):
    (a, na), (b, nb) = em(v, good & (h == 0)), em(v, good & (h == 1))
    base = (st['fwhm'] >= 0.6) & (na > 20) & (nb > 20) & np.isfinite(t)
    # remove the part predicted by the exposure's PSF ellipticity (fit on half A, applied to both)
    D = np.c_[np.ones(base.sum()), E1[base], E2[base]]; c = np.linalg.lstsq(D, a[base], rcond=None)[0]
    pa = np.zeros(ne); pa[base] = D @ c; ra, rb = a - pa, b - pa
    for tag, (x, y) in (('raw', (a, b)), ('minus PSF-e part', (ra, rb))):
        row = []
        for lo, hi in bins:
            m = base & (t >= lo) & (t < hi); idx = np.where(m)[0]
            k = np.unique(night[idx], return_inverse=True)[1]; nk = k.max() + 1; mem = [idx[k == j] for j in range(nk)]
            v0 = np.cov(x[idx], y[idx])[0, 1]
            bs = [np.cov(x[ii], y[ii])[0, 1] for ii in (np.concatenate([mem[j] for j in rng.integers(0, nk, nk)]) for _ in range(200))]
            row.append('t %3d-%3d s n=%5d var %.2e±%.1e' % (lo, hi, len(idx), v0, np.std(bs)))
        print('%s %-17s ' % (nm, tag) + ' | '.join(row), flush=True)
