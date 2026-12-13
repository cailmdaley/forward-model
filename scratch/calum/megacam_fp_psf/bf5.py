"""Bright vs faint per-exposure offset in ordinary seeing, settled: noise-free variance from split halves, pooled over
exposures, with exposure-bootstrap errors, in q1/q2 (ellipticity residual) and dM1/dM2 (e*T residual, as ablate3), and the
bright-faint cross-covariance. Bright = SNR above the exposure's median.   python bf5.py"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); snr = z['snr'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp')); del z
sT = Tp/(1 - dT); dM1 = (q1 + p1)*sT - p1*Tp; dM2 = (q2 + p2)*sT - p2*Tp
good = np.isfinite(dM1) & np.isfinite(dM2) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
ne = st['fwhm'].size
o = np.argsort(exp); b = np.searchsorted(exp[o], np.arange(ne + 1)); med = np.full(ne, np.nan)
for e in range(ne):
    if b[e+1] > b[e]: med[e] = np.median(snr[o[b[e]:b[e+1]]])
bright = snr > med[exp]
rng = np.random.default_rng(13); h = rng.integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
rest = st['fwhm'] >= 0.6
for nm, v in (('q1', q1), ('q2', q2), ('dM1', dM1), ('dM2', dM2)):
    (bA, n1), (bB, n2), (fA, n3), (fB, n4) = [em(v, good & (bright == br) & (h == hh)) for br in (True, False) for hh in (0, 1)]
    m = np.where(rest & (n1 > 5) & (n2 > 5) & (n3 > 5) & (n4 > 5))[0]
    def stats(idx):
        cb = np.mean((bA[idx] - bA[idx].mean())*(bB[idx] - bB[idx].mean())); cf = np.mean((fA[idx] - fA[idx].mean())*(fB[idx] - fB[idx].mean()))
        x = np.mean([np.mean((p[idx] - p[idx].mean())*(q[idx] - q[idx].mean())) for p, q in ((bA, fA), (bA, fB), (bB, fA), (bB, fB))])
        return cb, cf, x
    s0 = np.array(stats(m)); bs = np.array([stats(rng.choice(m, len(m))) for _ in range(200)]); e = bs.std(0)
    print('rest %-3s n=%d  var bright %+.2e±%.1e  var faint %+.2e±%.1e  cov bright×faint %+.2e±%.1e' % (nm, len(m), s0[0], e[0], s0[1], e[1], s0[2], e[2]), flush=True)
