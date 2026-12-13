"""How much of the per-exposure PSF offset is the flux mix of each exposure's stars?

Per exposure, the mean residual c = <star - PSFEx> in q1, q2 and dT, measured on two random halves A and B of the
reserve stars so that cov(A, B) is noise-free. Split the variance into the mean over exposures (a constant, which
enters rho1 as c^2 at every scale) and the exposure-to-exposure scatter. Then regress the scatter on the exposure's
reserve-star mean peak flux, mean 1/SNR, FWHM and star count, and on the within-exposure brighter-fatter prediction
(the exposure's pooled slope times its stars' mean peak flux). Noise-free R^2 = cov(fit_A, c_B)/cov(c_A, c_B).
  python bf2.py -> out/bf2.npz"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); mag = z['mag'].astype(float); snr = z['snr'].astype(float)
dT, q1, q2 = (z[k].astype(float) for k in ('dT', 'q1', 'q2'))
good = np.isfinite(dT) & np.isfinite(mag) & (snr > 0) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
exp, mag, snr, dT, q1, q2 = exp[good], mag[good], snr[good], dT[good], q1[good], q2[good]
del z
ne = st['fwhm'].size; Tm = st['Tmed'][exp]; P = 10**(-0.4*(mag - 20))/Tm
h = np.random.default_rng(5).integers(0, 2, len(exp))
def em(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], v[sel], ne)/np.maximum(n, 1), n
X = {nm: em(v, np.ones(len(exp), bool))[0] for nm, v in (('P', P), ('invsnr', 1/snr), ('mag', mag))}
X['fwhm'] = st['fwhm']; X['nstar'] = np.log(np.maximum(em(P, np.ones(len(exp), bool))[1], 1))
out = {}
for cls, csel in (('all', np.ones(ne, bool)), ('sharp', st['fwhm'] < 0.6), ('rest', st['fwhm'] >= 0.6)):
    for nm, v in (('q1', q1), ('q2', q2), ('dT', dT)):
        (a, na), (b, nb) = em(v, h == 0), em(v, h == 1)
        m = csel & (na > 20) & (nb > 20)
        mean = np.mean((a[m] + b[m])/2); var = np.cov(a[m], b[m])[0, 1]
        D = np.stack([np.ones(m.sum())] + [(X[k][m] - X[k][m].mean())/X[k][m].std() for k in ('P', 'invsnr', 'fwhm', 'nstar')], 1)
        ca = np.linalg.lstsq(D, a[m], rcond=None)[0]; fa = D @ ca
        R2 = np.cov(fa - fa.mean(), b[m])[0, 1]/var if var > 0 else np.nan
        cP = [np.corrcoef(X[k][m], a[m])[0, 1]*np.corrcoef(X[k][m], b[m])[0, 1] for k in ('P', 'invsnr', 'fwhm')]
        out[f'{nm}_{cls}'] = (mean, var, R2, *ca[1:])
        print('%-5s %-3s n=%5d mean %+.2e  noise-free rms %.2e  (mean^2/var %.2f)  R2 on [P,1/SNR,fwhm,log n] %.2f  coefs %s' % (
            cls, nm, m.sum(), mean, np.sqrt(max(var, 0)), mean**2/var if var > 0 else np.nan, R2, ' '.join('%+.1e' % c for c in ca[1:])), flush=True)
np.savez('out/bf2.npz', **{k: np.array(v) for k, v in out.items()})
