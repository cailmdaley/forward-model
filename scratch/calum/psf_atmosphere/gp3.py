"""Physically structured PSF interpolation, scored on fit5's held-out stars (see gp.py for data and scoring).
Field y = (e1, e2, t) minus the static map minus the exposure mean, per component a Gaussian process with kernel
  W3 (this exposure's stars only):
     sP^2 m(r/lP)                                  smooth field over the whole focal plane (Matern-5/6, von Karman form)
   + [same CCD] (sC^2 + sG^2 u~.u~')               each CCD's own offset and gradient (height and tilt of the chip)
   + sn^2 [same star]
  NB3 (plus the reserve stars of the six nearest exposures in time, production stars_flat):
     exp(-|dt|/tau) { sP^2 m(r/lP) + [same CCD](sC^2 + sG^2 u~.u~') }    drifting instrument, shared (tau = 170 min)
   + [same exposure] { sF^2 m(r/lF) + [same CCD] sc^2 }                   new in each exposure
   + sn_i^2 [same star], one noise per catalogue
u~ = position relative to the CCD centre [arcmin]. Hyperparameters by maximum marginal likelihood on a subsample
(precomputed distance matrices), prediction with all stars. Training stars thinned to f = 1, 0.25, 0.1; stars whose
size is > 30% off the exposure median are not trained on.
  python gp3.py ntask task -> out/gp3_<task>.npy (keys W3_<f>, NB3_<f>, th_*)
"""
import sys, glob, time, numpy as np
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
FR = (1.0, 0.25, 0.1); NNB = 6; NPER = 300; TAU = 170.; NH_CUR, NH_NB = 450, 60
MF = '/project/6001537/cmurray/megacam_fp_psf/'
fp = np.load(MF + 'out/fp.npz'); coef = fp['coef']; J = coef[:, :, 1:]
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt
CEN = np.stack([coef[:, 0] @ np.array([1, 1.024, 2.306]), coef[:, 1] @ np.array([1, 1.024, 2.306])], 1)   # CCD centres [arcmin]
C = np.load('out/coh.npz'); S_sf = C['S']
M = np.load('out/expmeta.npz'); names = M['names'].astype(np.int64); mjd = M['MJD_OBS']; night = M['night']
pos = {n: i for i, n in enumerate(names)}
NU = 5/6
_lr = np.linspace(np.log(1e-5), np.log(60), 4000); _m = (2**(1 - NU)/gamma(NU))*np.exp(_lr)**NU*kv(NU, np.exp(_lr))
def mat(r): return np.interp(np.log(np.maximum(r, 1e-5)), _lr, _m, right=0.)
def rot(e1, e2, cc):
    Jc = J[cc]; m = np.zeros((len(e1), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
def fine_of(cc, x, y): return cc*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
def uv(cc, x, y):
    A3 = np.stack([np.ones_like(x), x/1000, y/1000], 1); return np.stack([(A3*coef[cc, 0]).sum(1), (A3*coef[cc, 1]).sum(1)], 1)

z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
sexp = z['exp'].astype(np.int64)
order = np.argsort(sexp, kind='stable'); bnd = np.searchsorted(sexp[order], np.arange(len(names) + 1))
SF = {k: z[k] for k in ('ccd', 'x', 'y', 'q1', 'q2', 'dT', 'p1', 'p2', 'Tp')}; del z
def nb_field(i, rng):
    s = order[bnd[i]:bnd[i+1]]
    cc = SF['ccd'][s].astype(int); x, y = SF['x'][s].astype(float), SF['y'][s].astype(float)
    q1, q2, dT, p1, p2, Tp = (SF[k][s].astype(float) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
    Ts = Tp/(1 - dT); ok = np.isfinite(Ts + q1 + q2) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (Ts > 0)
    cc, x, y, q1, q2, p1, p2, Ts = cc[ok], x[ok], y[ok], q1[ok], q2[ok], p1[ok], p2[ok], Ts[ok]
    e1, e2 = rot(q1 + p1, q2 + p2, cc); F = np.stack([e1, e2, Ts/np.median(Ts) - 1], 1) - S_sf[fine_of(cc, x, y)]
    ok = abs(F[:, 2]) < 0.3; cc, x, y, F = cc[ok], x[ok], y[ok], F[ok]
    F -= F.mean(0); U = uv(cc, x, y)
    if len(F) > NPER: k = rng.choice(len(F), NPER, replace=False); U, F, cc = U[k], F[k], cc[k]
    return U, F, cc

class Geo:
    """pairwise geometry between star sets a and b"""
    def __init__(s, a, b):
        s.r = np.sqrt(((a['U'][:, None, :] - b['U'][None, :, :])**2).sum(-1))
        s.dt = np.exp(-abs(a['t'][:, None] - b['t'][None, :])/TAU)
        s.sg = (a['g'][:, None] == b['g'][None, :]).astype(float)
        s.sc = (a['c'][:, None] == b['c'][None, :]).astype(float)
        ua, ub = a['U'] - CEN[a['c']], b['U'] - CEN[b['c']]
        s.dot = s.sc*(ua @ ub.T)
NAMES = {'W3': ['sP', 'lP', 'sC', 'sG', 'sn0'], 'NB3': ['sP', 'lP', 'sC', 'sG', 'sF', 'lF', 'sc', 'sn0', 'sn1']}
def kern(G, th, var):
    p = dict(zip(NAMES[var], np.exp(th)))
    K = (p['sP']*mat(G.r/p['lP']) + G.sc*p['sC'] + p['sG']*G.dot)
    if var == 'NB3':
        K = K*G.dt + G.sg*(p['sF']*mat(G.r/p['lF']) + G.sc*p['sc'])
    return K
def noise(a, th, var):
    p = dict(zip(NAMES[var], np.exp(th))); return np.where(a['g'] == 0, p['sn0'], p.get('sn1', p['sn0']))
def nll(th, G, a, y, var):
    K = kern(G, th, var) + np.diag(noise(a, th, var) + 1e-12)
    try: cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError: return 1e10
    return 0.5*y @ cho_solve(cf, y, check_finite=False) + np.log(np.diag(cf[0])).sum()
def sub(a, k): return {kk: v[k] for kk, v in a.items()}
def fit(a, y, var, rng):
    g = a['g']; i0 = np.where(g == 0)[0]
    k = [rng.choice(i0, min(NH_CUR, len(i0)), replace=False)]
    for gg in np.unique(g[g > 0]): ii = np.where(g == gg)[0]; k.append(rng.choice(ii, min(NH_NB, len(ii)), replace=False))
    k = np.concatenate(k); A = sub(a, k); G = Geo(A, A); v = y.var()
    th0 = {'sP': v/3, 'lP': 30, 'sC': v/10, 'sG': v/300, 'sF': v/10, 'lF': 5, 'sc': v/30, 'sn0': v/2, 'sn1': v/2}
    bnds = {'lP': (0.5, 300), 'lF': (0.3, 100)}
    th = np.log([th0[n] for n in NAMES[var]])
    b = [tuple(np.log(bnds[n])) if n in bnds else (np.log(v) - 14, np.log(v) + 3) for n in NAMES[var]]
    r = minimize(nll, th, args=(G, A, y[k], var), method='L-BFGS-B', bounds=b, options=dict(maxiter=60))
    return r.x
def pred(a, y, s, th, var):
    K = kern(Geo(a, a), th, var) + np.diag(noise(a, th, var) + 1e-12); cf = cho_factor(K, lower=True, check_finite=False)
    return kern(Geo(s, a), th, var) @ cho_solve(cf, y, check_finite=False)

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
    se1, se2 = rot(s[ok, 0], s[ok, 1], cc); Texp = np.median(s[ok, 2][train])
    F = np.stack([se1, se2, s[ok, 2]/Texp - 1], 1)
    return cc, x, y, test, train, F, fine_of(cc, x, y)
SS = np.zeros((len(ALL), 1280, 3)); SN = np.zeros((len(ALL), 1280))
for i, f in enumerate(ALL):
    cc, x, y, test, train, F, fine = load(f); Fc = F[train] - F[train].mean(0)
    SN[i] = np.bincount(fine[train], minlength=1280)
    for j in range(3): SS[i, :, j] = np.bincount(fine[train], Fc[:, j], 1280)
SSt, SNt = SS.sum(0), SN.sum(0)
print('setup %.0f s' % (time.time() - t0), flush=True)
res = []
for f in ALL[TASK::NT]:
    te = time.time(); ia = ALL.index(f); name = int(f.split('-')[-1][:-4]); ie = pos[name]
    rng = np.random.default_rng(name + 1)
    cc, x, y, test, train, F, fine = load(f)
    S = (SSt - SS[ia])/np.maximum(SNt - SN[ia], 1)[:, None]
    U = uv(cc, x, y); r_all = F - S[fine]
    cand = np.where((night == night[ie]) & (np.arange(len(names)) != ie) & (bnd[1:] - bnd[:-1] >= 30))[0]
    nb = cand[np.argsort(abs(mjd[cand] - mjd[ie]))[:NNB]]
    NB = [nb_field(i, rng) for i in nb]
    nbs = dict(U=np.concatenate([q[0] for q in NB]), c=np.concatenate([q[2] for q in NB]),
               t=np.concatenate([np.full(len(q[0]), (mjd[i] - mjd[ie])*1440) for q, i in zip(NB, nb)]),
               g=np.concatenate([np.full(len(q[0]), k + 1) for k, q in enumerate(NB)]))
    nbF = np.concatenate([q[1] for q in NB])
    ts = dict(U=U[test], c=cc[test], t=np.zeros(test.sum()), g=np.zeros(test.sum(), int))
    out = dict(name=str(name), nb_dt=(mjd[nb] - mjd[ie])*1440)
    u01 = rng.random(len(cc))
    for fr in FR:
        tr = train & (u01 < fr) & (abs(r_all[:, 2] - np.median(r_all[train, 2])) < 0.3); tag = '%g' % fr
        mu = r_all[tr].mean(0); r = r_all - mu
        cur = dict(U=U[tr], c=cc[tr], t=np.zeros(tr.sum()), g=np.zeros(tr.sum(), int))
        for var in ('W3', 'NB3'):
            a = cur if var == 'W3' else {k: np.concatenate([cur[k], nbs[k]]) for k in cur}
            P = np.zeros((test.sum(), 3)); TH = []
            for j in range(3):
                yv = r[tr, j] if var == 'W3' else np.concatenate([r[tr, j], nbF[:, j]])
                th = fit(a, yv, var, rng); TH.append(th)
                P[:, j] = pred(a, yv, ts, th, var)
            out['%s_%s' % (var, tag)] = (S[fine] + mu)[test] + P; out['th_%s_%s' % (var, tag)] = np.array(TH)
    res.append(out)
    th = dict(zip(NAMES['NB3'], np.exp(out['th_NB3_1'][0])))
    print(name, 'NB3 e1: lP %.1f lF %.1f sP %.1e sF %.1e sC %.1e sc %.1e sn0 %.1e' % (th['lP'], th['lF'], th['sP'], th['sF'], th['sC'], th['sc'], th['sn0']),
          '%.0f s' % (time.time() - te), flush=True)
np.save('out/gp3_%d.npy' % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
