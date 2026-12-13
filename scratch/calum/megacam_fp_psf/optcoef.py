"""optcoef: can in-focus stars alone pin down the optical model per exposure? (from optfit.py)
How much of MegaCam's exposure-to-exposure PSF field pattern does a low-order optical model explain, against the PCA modes?

Per exposure, star moments (T, M1, M2) = (T, e1 T, e2 T) [arcsec^2] minus the exposure mean and the static pattern (fold-0
fine cells, as modecoef.py), averaged in coarse cells (CCD x 2 x 4) on two independent star halves A and B. For a basis X
(columns over 320 cells x 3 moments), each exposure's pattern is projected by count-weighted least squares, P. Since the
halves' noise is independent, sum_e (P m_A).W.(P m_B) / sum_e m_A.W.m_B is the fraction of the noise-free pattern variance
inside span(X), unbiased for any X. Scored on fold-1 exposures (the PCA modes and static map are learned on fold 0).
Bases, w = (u + i v)/R from the field centre, R = 36 arcmin:
  tilt         T: u, v                                  (focal plane tilted against focus: size gradient)
  tilt+focus   T: u, v, |w|^2                           (+ focus shift on a curved field: a bowl)
  2nd order    T: u, v, |w|^2, Re w^2, Im w^2; M1+iM2: complex coefficients on w, conj w, w^2, |w|^2, conj w^2
               (defocus x astigmatism, both at most linear in field: Jarvis, Schechter & Jain 2008)
  +heights     2nd order + h_c, h_c u, h_c v in T, h_c = each CCD's static size offset (fold 0): a height offset
               dz_c adds 2 dz_c x defocus(w), so the CCD offsets rescale with the exposure's focus and tilt
  ccd free     a free offset per CCD in T, M1, M2 (120 columns): the most any per-CCD-constant model can take
Also the same on PSFEx's residual (star - PSFEx), and each fold-0 PCA mode decomposed onto the optical terms.
  python optfit.py -> out/optfit.npz
"""
import time, numpy as np
t0 = time.time()
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); fp = np.load('out/fp.npz'); M = np.load('out/model_P2_K6.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64); ne = exp.max() + 1
x, y = z['x'].astype(float), z['y'].astype(float); u, v = fp['u'].astype(float), fp['v'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); S = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1); Px = np.stack([Tp, p1*Tp, p2*Tp], 1)
good = np.isfinite(S).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
fine = ccd*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3); nc = 320
fold = M['fold']; half = np.random.default_rng(7).integers(0, 2, len(exp))
# cell centres in the focal plane
cn = np.bincount(coarse[good], None, nc); cu = np.bincount(coarse[good], u[good], nc)/cn; cv = np.bincount(coarse[good], v[good], nc)/cn
R = 36.; w = (cu + 1j*cv)/R   # u, v are centred on the field (fp.npz)
print('field centre check: mean u, v %.2f %.2f' % (cu.mean(), cv.mean()), flush=True)
cc = np.arange(nc)//8
def Tcols(f): c = np.zeros((nc, 3)); c[:, 0] = f; return c.reshape(-1)
def Mcols(f):  # complex coefficient on f(w): two real columns
    a = np.zeros((nc, 3)); a[:, 1], a[:, 2] = f.real, f.imag
    b = np.zeros((nc, 3)); b[:, 1], b[:, 2] = -f.imag, f.real
    return [a.reshape(-1), b.reshape(-1)]
r2 = abs(w)**2
groups = {'T tilt': [Tcols(w.real), Tcols(w.imag)], 'T bowl': [Tcols(r2)], 'T astig-quad': [Tcols((w**2).real), Tcols((w**2).imag)],
          'M linear': Mcols(w) + Mcols(np.conj(w)), 'M quadratic': Mcols(w**2) + Mcols(r2 + 0j) + Mcols(np.conj(w)**2)}
def basis(names, extra=()): return np.stack([c for n in names for c in groups[n]] + list(extra), 1)
out = {'cu': cu, 'cv': cv}
for tag, field, mu, modes in (('psf', S, M['p_mu_0'], M['p_modes_0']), ('psfex_resid', S - Px, M['h_mu_0'], M['h_modes_0'])):
    emean = np.stack([np.bincount(exp[good], field[good, k], ne) for k in range(3)], 1)/np.maximum(np.bincount(exp[good], None, ne), 1)[:, None]
    G = field - emean[exp] - mu[fine]
    hc = mu[:, 0].reshape(40, 32).mean(1); hc -= hc.mean(); h = hc[cc]
    groups['heights'] = [Tcols(h), Tcols(h*w.real), Tcols(h*w.imag)]
    ccdfree = [np.where(np.repeat(cc == c, 3) & (np.tile(np.arange(3), nc) == k), 1., 0.) for c in range(40) for k in range(3)]
    pca = modes.reshape(nc*3, -1)
    order = ['T tilt', 'T bowl', 'T astig-quad', 'M linear', 'M quadratic']
    bases = {'PCA 1': pca[:, :1], 'PCA 3': pca[:, :3], 'PCA 8': pca[:, :8], 'tilt': basis(order[:1]), 'tilt+focus': basis(order[:2]),
             'size 2nd order': basis(order[:3]), 'shape 2nd order': basis(order[3:]), '2nd order': basis(order),
             '2nd order+heights': basis(order + ['heights']), 'ccd free': np.stack(ccdfree, 1),
             '2nd order+ccd free': np.concatenate([basis(order), np.stack(ccdfree, 1)], 1), 'PCA 3+2nd order': np.concatenate([pca[:, :3], basis(order)], 1)}
    X = bases['2nd order+heights']; ncol = X.shape[1]
    coefs = np.full((2, ne, ncol), np.nan)
    for hh in (0, 1):
        sel = good & (half == hh) & (fold[exp] == 1); key = exp[sel]*nc + coarse[sel]
        n = np.bincount(key, None, ne*nc).reshape(ne, nc)
        m = np.stack([np.bincount(key, G[sel, k], ne*nc) for k in range(3)], -1).reshape(ne, nc, 3)/np.maximum(n, 1)[..., None]
        for e in np.flatnonzero(fold == 1):
            if (n[e] > 0).sum() < 150: continue
            W = np.sqrt(np.repeat(n[e].astype(float), 3)); coefs[hh, e] = np.linalg.lstsq(X*W[:, None], m[e].reshape(-1)*W, rcond=None)[0]
    ok = np.isfinite(coefs).all((0, 2)); cA, cB = coefs[0][ok], coefs[1][ok]
    names = ['T u', 'T v', 'T |w|2', 'T Re w2', 'T Im w2'] + ['M %s %s' % (f, p) for f in ('w', 'wbar', 'w2', '|w|2', 'wbar2') for p in ('re', 'im')] + ['h', 'h u', 'h v']
    sig = np.array([np.cov(cA[:, j], cB[:, j])[0, 1] for j in range(ncol)]); noise_half = np.var(cA - cB, 0)/2
    nstar = np.bincount(exp[good & (fold[exp] == 1)], None, ne)[ok]
    print('\n%s: %d exposures, median reserve stars per exposure %d (each half ~%d)' % (tag, ok.sum(), np.median(nstar), np.median(nstar)/2))
    print('  %-14s %10s %10s %8s %8s' % ('coef', 'signal sd', 'noise sd', 'S/N all', 'S/N x3'))
    for j in range(ncol):
        s_ = np.sqrt(max(sig[j], 0)); nz = np.sqrt(noise_half[j]/2)    # noise of the mean of both halves
        print('  %-14s %10.2e %10.2e %8.1f %8.1f' % (names[j], s_, nz, s_/nz, s_/nz*np.sqrt(3)), flush=True)
        out['%s|%s' % (tag, names[j])] = (s_, nz)
np.savez('out/optcoef.npz', **{k: np.array(v) for k, v in out.items()})
print('done %.0f s' % (time.time() - t0))
