"""What does the per-exposure PSFEx ellipticity offset follow, if not star flux?

Offsets c (q1, q2, dT) per exposure from two random star halves A, B (noise-free variance cov(c_A, c_B)). Candidates,
each scored by cross-validated noise-free R^2 = cov(pred from A-trained fit, c_B)/cov(c_A, c_B), in 5 night-grouped folds:
  modes  the exposure's 8 focal-plane PSF mode amplitudes (out/modecoef.npz, half A), i.e. the PSF's own tilt/focus pattern
  psf    the exposure's mean PSF ellipticity (model p1, p2) and FWHM
  state  elevation, hour angle, temperature, humidity, hours into the night
  night  one offset per night (leave-one-exposure-out night mean, so it is honest)
  python bf3.py -> out/bf3.npz"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz'); mc = np.load('out/modecoef.npz')
exp = z['exp'].astype(np.int64); dT, q1, q2, p1, p2 = (z[k].astype(float) for k in ('dT', 'q1', 'q2', 'p1', 'p2'))
good = np.isfinite(dT) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & np.isfinite(p1) & np.isfinite(p2)
exp, dT, q1, q2, p1, p2 = exp[good], dT[good], q1[good], q2[good], p1[good], p2[good]
del z
ne = st['fwhm'].size; h = np.random.default_rng(5).integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
allsel = np.ones(len(exp), bool)
mp1, mp2 = em(p1, allsel)[0], em(p2, allsel)[0]
night = mc['night']; okm = mc['ok'].astype(bool)
feats = {'modes': mc['amps'][0],
         'psf': np.stack([mp1, mp2, st['fwhm']], 1),
         'state': np.stack([st['elev'], st['ha'], st['temp'], st['hum'], mc['hrs']], 1)}
feats['modes+psf+state'] = np.concatenate([feats['modes'], feats['psf'], feats['state']], 1)
out = {}
rng = np.random.default_rng(2); un = np.unique(night); fold_of = dict(zip(un, rng.integers(0, 5, len(un)))); fold = np.array([fold_of[n] for n in night])
for cls, csel in (('all', np.ones(ne, bool)), ('sharp', st['fwhm'] < 0.6), ('rest', st['fwhm'] >= 0.6)):
    for nm, v in (('q1', q1), ('q2', q2), ('dT', dT)):
        (a, na), (b, nb) = em(v, h == 0), em(v, h == 1)
        base = csel & (na > 20) & (nb > 20) & okm
        for fn, X in feats.items():
            m = base & np.isfinite(X).all(1); var = np.cov(a[m], b[m])[0, 1]; pred = np.full(ne, np.nan)
            Xs = (X - np.nanmean(X[m], 0))/np.nanstd(X[m], 0)
            for f in range(5):
                tr, te = m & (fold != f), m & (fold == f)
                D = np.c_[np.ones(tr.sum()), Xs[tr]]; c = np.linalg.lstsq(D, a[tr], rcond=None)[0]
                pred[te] = np.c_[np.ones(te.sum()), Xs[te]] @ c
            r2 = np.cov(pred[m], b[m])[0, 1]/var; out[f'{nm}_{cls}_{fn}'] = r2
        # night: leave-one-out night mean of half A, scored against half B
        m = base; key = np.unique(night[m], return_inverse=True)[1]; sA = np.bincount(key, a[m]); cnt = np.bincount(key)
        loo = (sA[key] - a[m])/np.maximum(cnt[key] - 1, 1); keep = cnt[key] > 1
        var = np.cov(a[m], b[m])[0, 1]; out[f'{nm}_{cls}_night'] = np.cov(loo[keep], b[m][keep])[0, 1]/var
        print('%-5s %-3s noise-free rms %.2e | R2 ' % (cls, nm, np.sqrt(max(var, 0))) + '  '.join('%s %.2f' % (k, out[f'{nm}_{cls}_{k}']) for k in list(feats) + ['night']), flush=True)
np.savez('out/bf3.npz', **out)
