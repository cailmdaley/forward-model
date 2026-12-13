"""GP against PSFEx refitted on the same simulated stars, both scored against the truth, on the v4s GalSim twins
(/scratch/cmurray/psfideal/v4s/sim-<exp>.npz, 6 exposures with saved star stamps).

PSFEx: the sibling thread's refit (psf_ideal_sims/psfex_fit.py + job_psfex.sh: ShapePipe container, default_0p7.psfex,
one model per CCD) on the twin's noisy star stamps, /scratch/cmurray/psfideal/v4s_psfex3/e<exp>_c<ccd>.psf (read only).
It is drawn and HSM-measured exactly as psfex_fit.score does (galsim.des.DES_PSFEx at (u - uc)/PIX + OFF0, 33x33,
scale 1, no_pixel; T = 2 sigma^2 PIX^2), at held-out stars, galaxy points and, for the residual GP, training stars.
Training stars: psfex_fit.prep's set, s_train & finite s_noisy T & finite stamp variance & non-empty stamp, on CCDs with
>= 10 of them; every .psf header has ACCEPTED == LOADED == that set. The GPs and P3 train on the same stars' noisy HSM
moments (the moments of the very stamps PSFEx saw); stars failing twin.py's extra cut (finite s_true/s_noisy, T > 0)
are counted in n_drop and dropped from the GP's set only. Held-out stars: s_test & s_selbox (as twin.py), disjoint
from s_train.
Brighter-fatter: sim.py multiplies star T (s_true and s_noisy) by 1 + BF_MAX 10^(-0.4 (mag - 16.5)) at the moment
level, but the stamps (so PSFEx) and the galaxy truth have none. Divided out here (BF=1 env keeps it), so every model
sees a BF-free PSF and the star truth matches the galaxy truth's physics.
Models, on (e1, e2, t = T/T_exp - 1), trained minus the training mean (code copied from twin.py):
  P3      per-CCD cubic least squares
  GP      Matern-5/6 + per-CCD offset and gradient, homoscedastic noise
  GPw     the same, per-star noise sn + sk (median snr/snr)^2
  GPw_true GPw's hyperparameters, trained on the true star moments (noise x 1e-4): the structural floor
  PSFEx   the refit
  PSFEx+GPw  GPw fitted (own hyperparameters) to star - PSFEx at the training stars, added to PSFEx
Scored on the points where every model is finite: xi+ (e) and xi_tt (t) pair sums by separation (twin.py's bins) and
sums of squared residuals, at held-out stars (s) and galaxy points (g). Per-point residuals kept as float32.
  python twin_v4s.py ntask task -> /scratch/cmurray/psfatm/twin_v4s/twin_v4s_<task>.npy
"""
import sys, os, glob, time, numpy as np, galsim, galsim.des
from astropy.io import fits
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
SIM = '/scratch/cmurray/psfideal/v4s'; PSFEX = '/scratch/cmurray/psfideal/v4s_psfex3'
OUT = '/scratch/cmurray/psfatm/twin_v4s'; os.makedirs(OUT, exist_ok=True)
PIX = 0.187; OFF0 = 3000.0; BF_MAX = 0.01; KEEP_BF = os.environ.get('BF') == '1'   # as psf_ideal_sims inputs.py/psfex_fit.py
NFIT = 1000; RB = np.array([0.1, 0.4, 1, 5, 10, 30, 60]); NB = len(RB) - 1
NU = 5/6
_lr = np.linspace(np.log(1e-5), np.log(200), 4000); _m = (2**(1 - NU)/gamma(NU))*np.exp(_lr)**NU*kv(NU, np.exp(_lr))
def mat(r): return np.interp(np.log(np.maximum(r, 1e-5)), _lr, _m, right=0.)
NAMES = ['sP', 'lP', 'sC', 'sG', 'sn', 'sk']

# ---- GP and polynomial code: copied from twin.py unchanged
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

# ---- PSFEx drawing and measurement: as psfex_fit.hsm / psfex_fit.score
def hsm(im):
    m = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if m.error_message: return np.nan, np.nan, np.nan
    return m.observed_shape.g1, m.observed_shape.g2, 2*m.moments_sigma**2*PIX**2
def psfex_at(e, u, v, c):
    P = np.full((len(u), 3), np.nan)
    for cc in np.unique(c):
        pf = os.path.join(PSFEX, 'e%s_c%02d.psf' % (e, cc))
        if not os.path.exists(pf): continue
        d = galsim.des.DES_PSFEx(pf); uc, vc = np.load(pf[:-4] + '_centre.npy')
        for i in np.where(c == cc)[0]:
            pos = galsim.PositionD((u[i] - uc)/PIX + OFF0, (v[i] - vc)/PIX + OFF0)
            P[i] = hsm(d.getPSF(pos).drawImage(nx=33, ny=33, scale=1.0, method='no_pixel'))
    return P

ALL = sorted(glob.glob(SIM + '/sim-*.npz'))
cu = np.zeros(40); lo = np.full((40, 2), 1e9); hi = np.full((40, 2), -1e9)
for f in ALL:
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
    te = time.time(); z = dict(np.load(f)); e = f.split('-')[-1][:-4]; rng = np.random.default_rng(int(e))
    st = np.load(SIM + '/stamps-%s.npz' % e); var = st['var']; nonempty = st['stamp'].sum((1, 2)) != 0
    if not KEEP_BF:
        bf = 1 + BF_MAX*10**(-0.4*(z['s_mag'] - 16.5))
        for k in ('s_true', 's_noisy'): z[k] = z[k].astype(float); z[k][:, 2] /= bf
    # psfex_fit.prep's training set, CCD by CCD
    pt = z['s_train'] & np.isfinite(z['s_noisy'][:, 2]) & np.isfinite(var) & nonempty
    for c in np.unique(z['s_ccd'][pt]):
        m = pt & (z['s_ccd'] == c)
        if m.sum() < 10 or not os.path.exists(os.path.join(PSFEX, 'e%s_c%02d.psf' % (e, c))): pt &= ~m
    nacc = np.array([[fits.getheader(p, 1).get(k, -1) for k in ('ACCEPTED', 'LOADED')] for p in sorted(glob.glob(PSFEX + '/e%s_c*.psf' % e))]).sum(0)
    ok = np.isfinite(z['s_true'][:, :3]).all(1) & np.isfinite(z['s_noisy'][:, :3]).all(1) & (z['s_noisy'][:, 2] > 0)
    tr = pt & ok; ts = ok & z['s_selbox'] & z['s_test']; gok = np.isfinite(z['g_true'][:, :3]).all(1)
    assert not (tr & ts).any()
    Texp = np.median(z['s_true'][tr, 2])
    def F(x): return np.stack([x[:, 0], x[:, 1], x[:, 2]/Texp - 1], 1)
    # PSFEx at held-out stars, galaxy points and training stars
    Ps = psfex_at(e, z['s_u'][ts], z['s_v'][ts], z['s_ccd'][ts]); Pg = psfex_at(e, z['g_u'][gok], z['g_v'][gok], z['g_ccd'][gok])
    Pt = psfex_at(e, z['s_u'][tr], z['s_v'][tr], z['s_ccd'][tr])
    tp = time.time() - te
    # common scoring points: PSFEx finite (a CCD without a .psf, or an HSM failure, removes the point for every model)
    fs, fg = np.isfinite(Ps).all(1), np.isfinite(Pg).all(1); ts[np.where(ts)[0][~fs]] = False; gok[np.where(gok)[0][~fg]] = False
    Ps, Pg = F(Ps[fs]), F(Pg[fg])
    ft = np.isfinite(Pt).all(1); Pt = F(Pt)
    A, S, Gp = pts(z, 's_', tr), pts(z, 's_', ts), pts(z, 'g_', gok); A['q'] = A['q']/np.median(A['q'])
    truth = {'s': F(z['s_true'][ts]), 'g': F(z['g_true'][gok])}
    out = dict(name=e, n_train=int(tr.sum()), n_psfex_train=int(pt.sum()), n_drop=int((pt & ~ok).sum()), psfex_acc_load=nacc,
               n_test=int(ts.sum()), n_gal=int(gok.sum()), n_psfex_fail=(int((~fs).sum()), int((~fg).sum()), int((~ft).sum())),
               Texp=Texp, keep_bf=KEEP_BF, t_psfex=tp)
    th = {}; P = {}
    Yn = F(z['s_noisy'][tr]); mu = Yn.mean(0); Yn = Yn - mu
    Yt = F(z['s_true'][tr]); mut = Yt.mean(0); Yt = Yt - mut
    ps, pg = poly(A, Yn, [S, Gp], 3); P['P3'] = (ps + mu, pg + mu)
    for het, gk in ((False, 'GP'), (True, 'GPw')):
        gs, gg, ws, wg = np.zeros((ts.sum(), 3)), np.zeros((gok.sum(), 3)), np.zeros((ts.sum(), 3)), np.zeros((gok.sum(), 3))
        for fld, cols in (('e', [0, 1]), ('t', [2])):
            th[gk + fld] = fit(A, Yn[:, cols], rng, het)
            a, b = pred(A, Yn[:, cols], [S, Gp], th[gk + fld], nvar(th[gk + fld], A['q'], len(cols), het)); gs[:, cols] = a; gg[:, cols] = b
            if het:
                a, b = pred(A, Yt[:, cols], [S, Gp], th[gk + fld], nvar(th[gk + fld], A['q'], len(cols), het)*1e-4); ws[:, cols] = a; wg[:, cols] = b
        P[gk] = (gs + mu, gg + mu)
        if het: P['GPw_true'] = (ws + mut, wg + mut)
    P['PSFEx'] = (Ps, Pg)
    # GPw on PSFEx's residual at the training stars (stars where the PSFEx draw failed are left out of this fit)
    Ar = sub(A, ft); Yr = F(z['s_noisy'][tr])[ft] - Pt[ft]; mur = Yr.mean(0); Yr = Yr - mur; Ar['q'] = Ar['q']/np.median(Ar['q'])
    rs, rg = np.zeros((ts.sum(), 3)), np.zeros((gok.sum(), 3))
    for fld, cols in (('e', [0, 1]), ('t', [2])):
        th['R' + fld] = fit(Ar, Yr[:, cols], rng, True)
        a, b = pred(Ar, Yr[:, cols], [S, Gp], th['R' + fld], nvar(th['R' + fld], Ar['q'], len(cols), True)); rs[:, cols] = a; rg[:, cols] = b
    P['PSFEx+GPw'] = (Ps + rs + mur, Pg + rg + mur)
    for k, (ps, pg) in P.items():
        ds, dg = ps - truth['s'], pg - truth['g']     # model - truth
        out[k] = dict(s=pairs(S['U'], ds), g=pairs(Gp['U'], dg), mse_s=(ds**2).sum(0), mse_g=(dg**2).sum(0),
                      mean_s=ds.mean(0), mean_g=dg.mean(0), d_s=ds.astype(np.float32), d_g=dg.astype(np.float32))
    out['U_s'], out['U_g'] = S['U'].astype(np.float32), Gp['U'].astype(np.float32)
    out['th'] = th; res.append(out)
    print(e, 'train %d (psfex %d, dropped %d, psfex accepted/loaded %d/%d)  test %d  gal %d  psfex fails %s  psfex draw %.0f s  total %.0f s'
          % (tr.sum(), pt.sum(), out['n_drop'], *nacc, ts.sum(), gok.sum(), out['n_psfex_fail'], tp, time.time() - te), flush=True)
    for k in P: print('   %-10s mean d(g) %+.2e %+.2e %+.2e  rms(g) %.2e %.2e %.2e' % (k, *out[k]['mean_g'], *np.sqrt(out[k]['mse_g']/gok.sum())), flush=True)
np.save(OUT + '/twin_v4s%s_%d.npy' % ('_bf' if KEEP_BF else '', TASK), np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
