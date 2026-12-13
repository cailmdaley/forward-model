"""Does the per-exposure PSFEx offset shrink with exposure time, as atmospheric anisotropy does (Heymans+ 2012, arXiv:1110.4913)?
Noise-free variance of the per-exposure mean residual (q1, q2, dT), from two random star halves, in bins of exposure time,
for sharp (<0.6") and ordinary seeing, for all stars and separately for bright / faint (split at each exposure's median SNR).
  python bf4.py -> out/bf4.npz"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); snr = z['snr'].astype(float); dT, q1, q2 = (z[k].astype(float) for k in ('dT', 'q1', 'q2'))
good = np.isfinite(dT) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (snr > 0)
exp, snr, dT, q1, q2 = exp[good], snr[good], dT[good], q1[good], q2[good]; del z
ne = st['fwhm'].size; h = np.random.default_rng(5).integers(0, 2, len(exp))
o = np.argsort(exp); b = np.searchsorted(exp[o], np.arange(ne + 1)); med = np.full(ne, np.nan)
for e in range(ne):
    if b[e+1] > b[e]: med[e] = np.median(snr[o[b[e]:b[e+1]]])
bright = snr > med[exp]
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
t = st['texp']; fw = st['fwhm']; out = {}
tb = [(0, 110), (110, 160), (160, 230), (230, 400)]
for cls, cs in (('sharp', fw < 0.6), ('rest', fw >= 0.6)):
    for sn, ss in (('all', np.ones(len(exp), bool)), ('bright', bright), ('faint', ~bright)):
        for nm, v in (('q1', q1), ('q2', q2), ('dT', dT)):
            (a, na), (c, nc) = em(v, ss & (h == 0)), em(v, ss & (h == 1))
            row = []
            for lo, hi in tb:
                m = cs & (t >= lo) & (t < hi) & (na > 10) & (nc > 10)
                if m.sum() < 50: row.append((np.nan, m.sum())); continue
                row.append((np.cov(a[m], c[m])[0, 1], m.sum()))
            out[f'{cls}_{sn}_{nm}'] = np.array(row)
            print('%-5s %-6s %-2s ' % (cls, sn, nm) + ' | '.join('t %3d-%3d n=%5d sd %s' % (lo, hi, r[1], ('%.2e' % np.sqrt(r[0])) if r[0] > 0 else ('neg' if np.isfinite(r[0]) else 'nan')) for (lo, hi), r in zip(tb, row)), flush=True)
np.savez('out/bf4.npz', **out)
