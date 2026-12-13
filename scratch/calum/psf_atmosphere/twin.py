"""Interpolation test on the GalSim twins (/scratch/cmurray/psfideal/v2/sim-<exp>.npz, 140 exposures): split each model's
error into fit noise and structure it cannot follow.

Each model is trained twice on the twin's training stars: on their noisy measured moments (s_noisy) and on their true
PSF moments (s_true). It is scored against s_true at the held-out stars and against g_true at galaxy positions. Trained on
truth, the residual is structure the model cannot follow; noisy minus true is fit noise. Statistic: xi+ of the
ellipticity residual between distinct points, by separation (per-object chromatic scatter from the twin's inverted v2
colours is uncorrelated between objects and drops out at r > 0).
Models, per exposure, on (e1, e2, t = T/T_exp - 1) minus the training mean:
  P2, P3  per-CCD quadratic / cubic least squares in moment space: PSFEx's structure without its pixel fit
  GP      Matern-5/6 over the focal plane + per-CCD offset and gradient (gp4's FPG kernel), hyperparameters by
          marginal likelihood on up to 1000 noisy stars; trained on truth with the noise term set to 1e-4 of that
  MIX2, MIX3  (P2 + GP)/2, (P3 + GP)/2
  GPw, P2w, P3w, MIX2w  the same with per-star noise variance sn + sk*(median snr/snr)^2 (GP: fitted; polynomials:
          inverse-variance weights from the GPw ellipticity fit). Twin star noise follows 1.17/snr^2.
  python twin.py ntask task -> out/twin_<task>.npy
"""
import sys, glob, time, numpy as np
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
NFIT = 1000; RB = np.array([0.1, 0.4, 1, 5, 10, 30, 60]); NB = len(RB) - 1
NU = 5/6
_lr = np.linspace(np.log(1e-5), np.log(200), 4000); _m = (2**(1 - NU)/gamma(NU))*np.exp(_lr)**NU*kv(NU, np.exp(_lr))
def mat(r): return np.interp(np.log(np.maximum(r, 1e-5)), _lr, _m, right=0.)
NAMES = ['sP', 'lP', 'sC', 'sG', 'sn', 'sk']   # noise variance per star: sn + sk*q, q = (median snr/snr)^2 (sk = 0 for the unweighted GP)

def geo(a, b):
    r = np.sqrt(((a['U'][:, None] - b['U'][None])**2).sum(-1)); sc = (a['c'][:, None] == b['c'][None]).astype(float)
    return r, sc, sc*(a['L'] @ b['L'].T)
def kern(G, th, nc):
    p = dict(zip(NAMES, np.exp(th))); r, sc, dot = G
    return np.kron(np.eye(nc), p['sP']*mat(r/p['lP']) + p['sC']*sc + p['sG']*dot)
def nvar(th, q, nc, het): return np.tile(np.exp(th[4]) + np.exp(th[5])*q*het, nc)
def nll(th, G, y, nc, q, het):
    K = kern(G, th, nc); K[np.diag_indices_from(K)] += nvar(th, q, nc, het) + 1e-12
    try: cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError: return 1e10
    return 0.5*y @ cho_solve(cf, y, check_finite=False) + np.log(np.diag(cf[0])).sum()
def sub(a, k): return {q: v[k] for q, v in a.items()}
def fit(a, Y, rng, het):
    if len(Y) > NFIT: k = rng.choice(len(Y), NFIT, replace=False); a = sub(a, k); Y = Y[k]
    y = Y.T.ravel(); v = y.var(); nc = Y.shape[1]
    th = np.log([v/3, 20., v/10, v/300, v/2 if not het else v/20, v/2])
    b = [(np.log(v) - 14, np.log(v) + 3), (np.log(0.5), np.log(300)), (np.log(v) - 14, np.log(v) + 3), (np.log(v) - 14, np.log(v) + 3), (np.log(v) - 16, np.log(v) + 3), (np.log(v) - 16, np.log(v) + 3)]
    if not het: th, b = th[:5], b[:5]
    th = minimize(lambda t: nll(np.r_[t, -50.] if not het else t, geo(a, a), y, nc, a['q'], het), th, method='L-BFGS-B', bounds=b, options=dict(maxiter=60)).x
    return np.r_[th, -50.] if not het else th
def pred(a, Y, targets, th, nv):
    nc = Y.shape[1]; K = kern(geo(a, a), th, nc); K[np.diag_indices_from(K)] += nv + 1e-12
    w = cho_solve(cho_factor(K, lower=True, check_finite=False), Y.T.ravel(), check_finite=False)
    return [(kern(geo(s, a), th, nc) @ w).reshape(nc, -1).T for s in targets]
def poly(a, Y, targets, deg, w=None):
    """per-CCD least-squares polynomial in the CCD-local position; degree lowered where a CCD has too few stars"""
    def X(L, d):
        x, y = L[:, 0], L[:, 1]; cols = [np.ones_like(x)]
        for k in range(1, d + 1): cols += [x**(k - j)*y**j for j in range(k + 1)]
        return np.stack(cols, 1)
    outs = [np.zeros((len(s['c']), Y.shape[1])) for s in targets]
    for c in np.unique(a['c']):
        m = a['c'] == c; n = m.sum(); d = deg
        while d > 0 and n < 2*(d + 1)*(d + 2)//2: d -= 1
        sw = np.ones(n) if w is None else np.sqrt(w[m])
        coef = np.linalg.lstsq(X(a['L'][m], d)*sw[:, None], Y[m]*sw[:, None], rcond=None)[0]
        for s, o in zip(targets, outs):
            ms = s['c'] == c
            if ms.any(): o[ms] = X(s['L'][ms], d) @ coef
    return outs
def pairs(U, d):
    n = len(U); iu = np.triu_indices(n, 1); rr = np.hypot(*(U[iu[0]] - U[iu[1]]).T)
    k = np.searchsorted(RB, rr) - 1; m = (k >= 0) & (k < NB)
    a, b, k = d[iu[0][m]], d[iu[1][m]], k[m]
    return np.stack([np.bincount(k, minlength=NB), np.bincount(k, (a[:, :2]*b[:, :2]).sum(1), NB), np.bincount(k, a[:, 2]*b[:, 2], NB)])

ALL = sorted(glob.glob('/scratch/cmurray/psfideal/v2/sim-*.npz'))
# CCD centres and half-sizes from all twins' star positions, for the CCD-local coordinate
cu, cv, cn = np.zeros(40), np.zeros(40), np.zeros(40); lo = np.full((40, 2), 1e9); hi = np.full((40, 2), -1e9)
for f in ALL[::7]:
    z = np.load(f); c = z['s_ccd']; U = np.stack([z['s_u'], z['s_v']], 1)/60
    for j in range(40):
        m = c == j
        if m.any(): lo[j] = np.minimum(lo[j], U[m].min(0)); hi[j] = np.maximum(hi[j], U[m].max(0))
CEN = (lo + hi)/2; HALF = (hi - lo)/2
def pts(z, pre, m):
    c = z[pre + 'ccd'][m]; U = np.stack([z[pre + 'u'][m], z[pre + 'v'][m]], 1)/60
    return dict(U=U, c=c, L=(U - CEN[c])/HALF[c], q=1/np.maximum(z[pre + 'snr'][m], 1)**2 if pre == 's_' else np.zeros(m.sum()))
res = []
for f in ALL[TASK::NT]:
    te = time.time(); z = np.load(f); name = f.split('-')[-1][:-4]; rng = np.random.default_rng(int(name))
    ok = z['s_selbox'] & np.isfinite(z['s_true'][:, :3]).all(1) & np.isfinite(z['s_noisy'][:, :3]).all(1) & (z['s_noisy'][:, 2] > 0)
    tr, ts = ok & z['s_train'], ok & z['s_test']; gok = np.isfinite(z['g_true'][:, :3]).all(1)
    Texp = np.median(z['s_true'][tr, 2])
    def F(x): return np.stack([x[:, 0], x[:, 1], x[:, 2]/Texp - 1], 1)
    A, S, Gp = pts(z, 's_', tr), pts(z, 's_', ts), pts(z, 'g_', gok); A['q'] = A['q']/np.median(A['q'])
    truth = {'s': F(z['s_true'][ts]), 'g': F(z['g_true'][gok])}
    out = dict(name=name, n_train=int(tr.sum()), n_test=int(ts.sum()), n_gal=int(gok.sum()), Texp=Texp)
    th = {}
    for src in ('noisy', 'true'):
        Y = F(z['s_' + src][tr]); mu = Y.mean(0); Y = Y - mu; P = {}
        for deg in (2, 3):
            ps, pg = poly(A, Y, [S, Gp], deg); P['P%d' % deg] = (ps, pg)
        for het, gk in ((False, 'GP'), (True, 'GPw')):
            gs, gg = np.zeros((ts.sum(), 3)), np.zeros((gok.sum(), 3))
            for fld, cols in (('e', [0, 1]), ('t', [2])):
                if src == 'noisy': th[gk + fld] = fit(A, Y[:, cols], rng, het)
                nv = nvar(th[gk + fld], A['q'], len(cols), het)*(1 if src == 'noisy' else 1e-4)
                a, b = pred(A, Y[:, cols], [S, Gp], th[gk + fld], nv); gs[:, cols] = a; gg[:, cols] = b
            P[gk] = (gs, gg)
        # inverse-variance weighted polynomials, with the weighted GP's fitted noise law for ellipticity
        wv = 1/nvar(th['GPwe'], A['q'], 1, True)
        for deg in (2, 3):
            ps, pg = poly(A, Y, [S, Gp], deg, wv); P['P%dw' % deg] = (ps, pg)
        gs, gg = P['GP']
        for d in (2, 3): P['MIX%d' % d] = (0.5*(P['P%d' % d][0] + gs), 0.5*(P['P%d' % d][1] + gg))
        P['MIX2w'] = (0.5*(P['P2w'][0] + P['GPw'][0]), 0.5*(P['P2w'][1] + P['GPw'][1]))
        for k, (ps, pg) in P.items():
            out['%s_%s' % (k, src)] = dict(s=pairs(S['U'], truth['s'] - (ps + mu)), g=pairs(Gp['U'], truth['g'] - (pg + mu)),
                                         mse_s=((truth['s'] - (ps + mu))**2).sum(0), mse_g=((truth['g'] - (pg + mu))**2).sum(0))
    out['th'] = th; res.append(out)
    p = np.exp(th['GPwe']); print(name, 'GPw e: sP %.1e lP %.1f sC %.1e sG %.1e sn %.1e sk %.1e' % tuple(p), 'n %d/%d/%d %.0f s' % (tr.sum(), ts.sum(), gok.sum(), time.time() - te), flush=True)
np.save('out/twin_%d.npy' % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
