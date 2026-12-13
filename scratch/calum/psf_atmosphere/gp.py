"""PSF interpolation models scored on held-out stars, on the 140 exposures re-fitted by psf-star-selection-from-des-y6
(fit5, variant 'box': PSFEx rendered at the star's position, 0.7 px). Read only: /scratch/cmurray/starsel/fit5/.

Field per star: (e1, e2, t) in the focal-plane frame (u east, v north), t = T/T_exp - 1 with T_exp the median T of
the exposure's training stars. Training stars: the 'box' selection minus the hashed held-out fifth (c_test). Score
stars: the held-out fifth the box selection would have kept. Models, each predicting (e1, e2, t) at every score star:
  PX       PSFEx (box, position rendering)
  C2       per-CCD quadratic in pixel x, y, fitted on training stars: a PSFEx proxy in moment space, for the sparse runs
  IN       instrument: static map (fit5 training stars of the other 139 exposures) + exposure mean + K tilt/focus modes fitted on training stars (coh.py)
  IN+GP    IN + a Gaussian process on its residual over the whole focal plane, anisotropic von Karman (Matern 5/6)
           kernel + white noise, hyperparameters by maximum marginal likelihood per exposure and component
  IN+GPs   as IN+GP with survey hyperparameters (median over the other exposures): strength borrowed across exposures
  PX+GP    PSFEx + the same GP on PSFEx's training-star residuals
Sparse runs: training stars thinned at random to a fraction f (C2, IN, IN+GP, IN+GPs refitted; PSFEx is not).
  python gp.py ntask task [ml|survey] -> out/gp_<task>.npy (ml) or out/gps_<task>.npy (survey: IN+GPs, needs out/gp_thsurvey.npy)
"""
import sys, os, glob, time, json, numpy as np
from scipy.special import kv, gamma
import os
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT = int(sys.argv[1]) if len(sys.argv) > 1 else 1; TASK = int(sys.argv[2]) if len(sys.argv) > 2 else 0
FR = (1.0, 0.25, 0.1)
MF = '/project/6001537/cmurray/megacam_fp_psf/'
fp = np.load(MF + 'out/fp.npz'); coef = fp['coef']; J = coef[:, :, 1:]
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt    # orthogonal part only: rotation/reflection. The full Jacobian's anisotropic
                                               # scale (0.993-1.0) would add a fake e ~0.005 to residuals (bug found 9 Dec)
C = np.load(os.environ.get('COH', 'out/coh.npz')); S, modes = C['S'], C['modes']; K = modes.shape[2]
files = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))[TASK::NT]
NU = 5/6
_lr = np.linspace(np.log(1e-5), np.log(60), 4000); _r = np.exp(_lr)
_m = (2**(1 - NU)/gamma(NU))*_r**NU*kv(NU, _r)
def matern(r):
    """Matern-5/6 (von Karman form) correlation, tabulated in log r"""
    return np.interp(np.log(np.maximum(r, 1e-5)), _lr, _m, right=0.)
def kern(Da, Db, th):
    """th = (log sig2, log ell, q_logit, phi); D in arcmin"""
    s2, ell, q, ph = np.exp(th[0]), np.exp(th[1]), 0.2 + 0.8/(1 + np.exp(-th[2])), th[3]
    c, s = np.cos(ph), np.sin(ph)
    a = (Da[:, None, 0] - Db[None, :, 0]); b = (Da[:, None, 1] - Db[None, :, 1])
    x1 = c*a + s*b; x2 = -s*a + c*b
    return s2*matern(np.sqrt(x1**2 + (x2/q)**2)/ell)
def nll(th, D, y):
    Kxx = kern(D, D, th[:4]) + (np.exp(th[4]) + 1e-10)*np.eye(len(y))
    try: cf = cho_factor(Kxx, lower=True)
    except np.linalg.LinAlgError: return 1e10
    a = cho_solve(cf, y); return 0.5*y @ a + np.log(np.diag(cf[0])).sum()
NHYP = 900
def gp_fit(D, y):
    """maximum marginal likelihood on a random subset of NHYP stars (prediction uses all)"""
    if len(y) > NHYP:
        i = rng.choice(len(y), NHYP, replace=False); D, y = D[i], y[i]
    v = y.var(); th0 = np.array([np.log(v/2), np.log(5.), 1.0, 0.3, np.log(v/2)])
    best = None
    for st in (th0, th0 + np.array([0, np.log(5), 0, np.pi/2, 0])):
        r = minimize(nll, st, args=(D, y), method='L-BFGS-B',
                     bounds=[(np.log(v)-12, np.log(v)+3), (np.log(0.3), np.log(300)), (-4, 6), (-np.pi, 2*np.pi), (np.log(v)-12, np.log(v)+1)],
                     options=dict(maxiter=80))
        if best is None or r.fun < best.fun: best = r
    return best.x
def gp_pred(D, y, Ds, th):
    Kxx = kern(D, D, th[:4]) + (np.exp(th[4]) + 1e-10)*np.eye(len(y)); cf = cho_factor(Kxx, lower=True)
    return kern(Ds, D, th[:4]) @ cho_solve(cf, y)
def rot(e1, e2, cc):
    Jc = J[cc]; m = np.zeros((len(e1), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
def c2_fit(cc, x, y, F, tr, sc):
    P = np.zeros((len(cc), 3))
    for c in np.unique(cc):
        m = cc == c; mt = m & tr
        A = lambda i: np.stack([np.ones(i.sum()), x[i], y[i], x[i]**2, x[i]*y[i], y[i]**2], 1)
        if mt.sum() >= 8: P[m] = A(m) @ np.linalg.lstsq(A(mt), F[mt], rcond=None)[0]
        elif mt.sum() > 0: P[m] = F[mt].mean(0)
        else: P[m] = F[tr].mean(0)
    return P

rng = np.random.default_rng(11 + TASK)
MODE = sys.argv[3] if len(sys.argv) > 3 else 'ml'       # 'ml': all models; 'survey': IN and IN+GPs only, fixed hyperparameters
THS = np.load('out/gp_thsurvey.npy') if MODE == 'survey' else None   # (3, 5): median IN_1 hyperparameters over exposures
ALL = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
def load(f):
    z = np.load(f)
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    sb = z['all_sel_box'][meas]; s, m = z['star'], z['box_pha']
    ok = np.isfinite(s).all(1) & np.isfinite(m).all(1) & (s[:, 2] > 0) & (m[:, 2] > 0) & sb
    cc = z['c_ccd'][ok].astype(int); x, y = z['c_XWIN_IMAGE'][ok], z['c_YWIN_IMAGE'][ok]
    test = z['c_test'][ok]; train = ~test
    se1, se2 = rot(s[ok, 0], s[ok, 1], cc); pe1, pe2 = rot(m[ok, 0], m[ok, 1], cc)
    Texp = np.median(s[ok, 2][train])
    F = np.stack([se1, se2, s[ok, 2]/Texp - 1], 1); PX = np.stack([pe1, pe2, m[ok, 2]/Texp - 1], 1)
    fine = cc*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
    return z, ok, cc, x, y, test, train, Texp, F, PX, fine
# static map learned on fit5's own training stars, leaving out the exposure being modelled
SS = np.zeros((len(ALL), 1280, 3)); SN = np.zeros((len(ALL), 1280))
for i, f in enumerate(ALL):
    z, ok, cc, x, y, test, train, Texp, F, PX, fine = load(f)
    Fc = F[train] - F[train].mean(0)
    SN[i] = np.bincount(fine[train], minlength=1280)
    for j in range(3): SS[i, :, j] = np.bincount(fine[train], Fc[:, j], 1280)
SSt, SNt = SS.sum(0), SN.sum(0)
print('static map from %d fit5 exposures, %.0f s' % (len(ALL), time.time() - t0), flush=True)
res = []
for f in files:
    te = time.time(); i_all = ALL.index(f)
    z, ok, cc, x, y, test, train, Texp, F, PX, fine = load(f)
    S = (SSt - SS[i_all])/np.maximum(SNt - SN[i_all], 1)[:, None]
    A3 = np.stack([np.ones_like(x), x/1000, y/1000], 1)
    U = np.stack([(A3*coef[cc, 0]).sum(1), (A3*coef[cc, 1]).sum(1)], 1)     # arcmin
    coarse = cc*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3)
    Xm = modes[coarse]
    out = dict(name=f.split('-')[-1][:-4], n_train=int(train.sum()), n_test=int(test.sum()), Texp=float(Texp),
               U=U[test], ccd=cc[test], snr=z['c_SNR_WIN'][ok][test], F=F[test], PX=PX[test], ntrain_ccd=np.bincount(cc[train], minlength=40))
    u01 = rng.random(len(cc))
    for fr in FR:
        tr = train & (u01 < fr); tag = '%g' % fr
        C2 = c2_fit(cc, x/2048, y/4612, F, tr, test)
        base = S[fine] + F[tr].mean(0) - S[fine][tr].mean(0)
        r0 = (F - base)[tr]; a = np.linalg.lstsq(Xm[tr].reshape(-1, K), r0.reshape(-1), rcond=None)[0]
        IN = base + Xm @ a
        out['C2_' + tag] = C2[test]; out['IN_' + tag] = IN[test]
        bases = {} if MODE == 'survey' else ({'IN': IN} if fr < 1 else {'IN': IN, 'PX': PX})
        if MODE == 'survey':
            Gs = np.zeros((test.sum(), 3))
            for j in range(3):
                yv = (F - IN)[tr, j]; mu = yv.mean(); Gs[:, j] = gp_pred(U[tr], yv - mu, U[test], THS[j]) + mu
            out['IN+GPs_' + tag] = IN[test] + Gs
        for bn, B in bases.items():
            G = np.zeros((test.sum(), 3)); TH = np.zeros((3, 5))
            for j in range(3):
                yv = (F - B)[tr, j]; mu = yv.mean()
                th = gp_fit(U[tr], yv - mu); TH[j] = th
                G[:, j] = gp_pred(U[tr], yv - mu, U[test], th) + mu
            out['%s+GP_%s' % (bn, tag)] = B[test] + G; out['th_%s_%s' % (bn, tag)] = TH
    res.append(out)
    print(out['name'], 'train %d test %d T %.3f  %.0f s' % (out['n_train'], out['n_test'], Texp, time.time() - te),
          'th IN', np.round(out['th_IN_1'][:, :2], 2).tolist() if 'th_IN_1' in out else '', flush=True)
np.save(('out/gp_%d.npy' if MODE == 'ml' else 'out/gps_%d.npy') % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
