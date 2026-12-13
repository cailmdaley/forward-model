"""bf2/bf3 redone on the e*T residuals (dM1, dM2, as ablate3 and rho1 use) with exposure-bootstrap errors, ordinary seeing
(FWHM >= 0.6"). Per-exposure offset from two random star halves A, B; noise-free variance cov(A, B). Predictors fitted on A
in 5 night-grouped folds, scored as cov(pred, B)/cov(A, B):
  flux   mean peak flux, mean 1/SNR, FWHM, log star count      texp   exposure time (atmospheric anisotropy averages down)
  modes  8 focal-plane mode amplitudes                          state  elevation, HA, temperature, humidity, hour
  psf    exposure mean PSF e1, e2                               night  leave-one-out night mean
Errors: 200 bootstrap resamples of nights.   python bf6.py -> out/bf6.npz"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz'); mc = np.load('out/modecoef.npz')
exp = z['exp'].astype(np.int64); snr = z['snr'].astype(float); mag = z['mag'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp')); del z
sT = Tp/(1 - dT); dM1 = (q1 + p1)*sT - p1*Tp; dM2 = (q2 + p2)*sT - p2*Tp
good = np.isfinite(dM1) & np.isfinite(dM2) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (snr > 0) & np.isfinite(mag)
ne = st['fwhm'].size; h = np.random.default_rng(5).integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
A = good; Tm = st['Tmed'][exp]; P = 10**(-0.4*(mag - 20))/Tm
X = {'flux': np.stack([em(P, A)[0], em(1/snr, A)[0], st['fwhm'], np.log(np.maximum(em(P, A)[1], 1))], 1),
     'texp': st['texp'][:, None], 'modes': mc['amps'][0],
     'state': np.stack([st['elev'], st['ha'], st['temp'], st['hum'], mc['hrs']], 1),
     'psf': np.stack([em(p1, A)[0], em(p2, A)[0]], 1)}
night = mc['night']; rng = np.random.default_rng(2); un = np.unique(night); fo = dict(zip(un, rng.integers(0, 5, len(un)))); fold = np.array([fo[n] for n in night])
out = {}
for nm, v in (('dM1', dM1), ('dM2', dM2)):
    (a, na), (b, nb) = em(v, good & (h == 0)), em(v, good & (h == 1))
    m = (st['fwhm'] >= 0.6) & (na > 20) & (nb > 20) & mc['ok'].astype(bool)
    for k in X: m &= np.isfinite(X[k]).all(1)
    preds = {}
    for fn, F in X.items():
        Fs = (F - F[m].mean(0))/F[m].std(0); p = np.full(ne, np.nan)
        for f in range(5):
            tr, te = m & (fold != f), m & (fold == f)
            c = np.linalg.lstsq(np.c_[np.ones(tr.sum()), Fs[tr]], a[tr], rcond=None)[0]; p[te] = np.c_[np.ones(te.sum()), Fs[te]] @ c
        preds[fn] = p
    idx = np.where(m)[0]; key = np.unique(night[idx], return_inverse=True)[1]
    sA = np.bincount(key, a[idx]); cnt = np.bincount(key); loo = np.full(ne, np.nan)
    loo[idx] = np.where(cnt[key] > 1, (sA[key] - a[idx])/np.maximum(cnt[key] - 1, 1), np.nan); preds['night'] = loo
    nk = key.max() + 1; members = [idx[key == k] for k in range(nk)]
    def stat(ii):
        var = np.cov(a[ii], b[ii])[0, 1]; r = {'var': var}
        for fn, p in preds.items():
            j = ii[np.isfinite(p[ii])]; r[fn] = np.cov(p[j], b[j])[0, 1]/var
        return r
    s0 = stat(idx); bs = [stat(np.concatenate([members[k] for k in rng.integers(0, nk, nk)])) for _ in range(200)]
    e = {k: np.std([x[k] for x in bs]) for k in s0}
    out[nm] = s0; out[nm + '_err'] = e
    print('%s n=%d noise-free var %.2e±%.1e (rms %.2e) | R2 ' % (nm, m.sum(), s0['var'], e['var'], np.sqrt(max(s0['var'], 0))) +
          '  '.join('%s %.2f±%.2f' % (k, s0[k], e[k]) for k in preds), flush=True)
np.savez('out/bf6.npz', **{k: np.array(list(v.items()), dtype=object) for k, v in out.items()})
