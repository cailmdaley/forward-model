"""gp6: does the GP lose to PSFEx at 1-5' because its short-scale and within-CCD hyperparameters were fitted on a
450-star subsample (mean spacing ~2.8', ~11 stars per CCD)? W6 = gp4's W4 kernel (sP, lP, sM kept at gp4's fitted
values) plus a per-CCD quadratic+cubic term (PSFEx's within-CCD freedom) and a short-scale Matern sS m(r/lS); those,
sC, sG and the noise are fitted by marginal likelihood on up to 1500 of the exposure's training stars
(4x gp4's 450; a cap so a 5,800-star exposure still fits in time), and prediction uses all of them.
  python gp6.py ntask task -> out/gp6_<task>.npy   (needs out/gp4_*.npy)
"""
import sys, glob, time, numpy as np
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
FR = (1.0,); NNB = 6; NPER = 300; TAU = 170.; NH_CUR, NH_NB = 450, 60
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
    F -= F.mean(0); U = uv(cc, x, y); fi = fine_of(cc, x, y)
    if len(F) > NPER: k = rng.choice(len(F), NPER, replace=False); U, F, cc, fi = U[k], F[k], cc[k], fi[k]
    return U, F, cc, fi

KE, KT = 10, 3
WM = np.load('out/wmodes.npz'); VE = WM['e_V'][:, :KE].astype(float); LE = WM['e_w'][:KE]; VT = WM['t_V'][:, :KT].astype(float); LT = WM['t_w'][:KT]
CF = np.load(MF + 'out/fit5_corr_pha.npz'); CF_exp = CF['expnum']

def cub(u):
    """quadratic and cubic monomials of the CCD-centred position, scaled to the CCD half-size (~3.2' x 7.2')"""
    x, y = u[:, 0]/3.2, u[:, 1]/7.2
    return np.stack([x*x, x*y, y*y, x**3, x*x*y, x*y*y, y**3], 1)
class Geo:
    """pairwise geometry between point sets a and b"""
    def __init__(s, a, b):
        s.r = np.sqrt(((a['U'][:, None, :] - b['U'][None, :, :])**2).sum(-1))
        s.dt = np.exp(-abs(a['t'][:, None] - b['t'][None, :])/TAU)
        s.sg = (a['g'][:, None] == b['g'][None, :]).astype(float)
        s.sc = (a['c'][:, None] == b['c'][None, :]).astype(float)
        ua, ub = a['U'] - CEN[a['c']], b['U'] - CEN[b['c']]
        s.dot = s.sc*(ua @ ub.T); s.q = s.sc*(cub(ua) @ cub(ub).T)
def phi(a, field):
    """mode loadings at each point: (ncomp*n, K), components stacked"""
    if field == 'e': return np.concatenate([VE[a['f']], VE[1280 + a['f']]], 0)
    return VT[a['f']]
NAMES = {'W4': ['sP', 'lP', 'sC', 'sG', 'sM', 'sn0'], 'NB4': ['sP', 'lP', 'sC', 'sG', 'sM', 'sF', 'lF', 'sc', 'sMf', 'sn0', 'sn1'],
         'FPG': ['sP', 'lP', 'sC', 'sG', 'sn0'],
         'W6': ['sP', 'lP', 'sC', 'sG', 'sM', 'sn0', 'sQ', 'sS', 'lS']}
def kern(G, a, b, th, var, field):
    p = dict(zip(NAMES[var], np.exp(th))); nc = 2 if field == 'e' else 1
    K = p['sP']*mat(G.r/p['lP']) + G.sc*p['sC'] + p['sG']*G.dot
    if var == 'W6': K = K + p['sQ']*G.q + p['sS']*mat(G.r/p['lS'])
    if var == 'NB4': K = K*G.dt + G.sg*(p['sF']*mat(G.r/p['lF']) + G.sc*p['sc'])
    K = np.kron(np.eye(nc), K)
    if var != 'FPG':
        lam = LE if field == 'e' else LT
        Mk = (phi(a, field)*lam) @ phi(b, field).T
        if var == 'NB4': D = p['sM']*G.dt + p['sMf']*G.sg
        else: D = p['sM']
        K = K + Mk*(np.tile(D, (nc, nc)) if np.ndim(D) else D)
    return K
def noise(a, th, var, field):
    p = dict(zip(NAMES[var], np.exp(th))); nc = 2 if field == 'e' else 1
    return np.tile(np.where(a['g'] == 0, p['sn0'], p.get('sn1', p['sn0'])), nc)
def nll(th, G, a, y, var, field):
    K = kern(G, a, a, th, var, field) + np.diag(noise(a, th, var, field) + 1e-12)
    try: cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError: return 1e10
    return 0.5*y @ cho_solve(cf, y, check_finite=False) + np.log(np.diag(cf[0])).sum()
def sub(a, k): return {kk: v[k] for kk, v in a.items()}
def fit(a, Y, var, field, rng):
    """Y: (n, ncomp) targets"""
    g = a['g']; i0 = np.where(g == 0)[0]
    k = [rng.choice(i0, min(NH_CUR, len(i0)), replace=False)]
    for gg in np.unique(g[g > 0]): ii = np.where(g == gg)[0]; k.append(rng.choice(ii, min(NH_NB, len(ii)), replace=False))
    k = np.concatenate(k); A = sub(a, k); G = Geo(A, A); y = Y[k].T.ravel(); v = y.var()
    th0 = {'sP': v/3, 'lP': 30, 'sC': v/10, 'sG': v/300, 'sM': 1., 'sF': v/10, 'lF': 5, 'sc': v/30, 'sMf': 0.3, 'sn0': v/2, 'sn1': v/2}
    bnds = {'lP': (0.5, 300), 'lF': (0.3, 100), 'sM': (1e-3, 30), 'sMf': (1e-3, 30)}
    th = np.log([th0[n] for n in NAMES[var]])
    b = [tuple(np.log(bnds[n])) if n in bnds else (np.log(v) - 14, np.log(v) + 3) for n in NAMES[var]]
    r = minimize(nll, th, args=(G, A, y, var, field), method='L-BFGS-B', bounds=b, options=dict(maxiter=60))
    return r.x
def pred(a, Y, s, th, var, field):
    y = Y.T.ravel(); nc = Y.shape[1]
    K = kern(Geo(a, a), a, a, th, var, field) + np.diag(noise(a, th, var, field) + 1e-12); cf = cho_factor(K, lower=True, check_finite=False)
    P = kern(Geo(s, a), s, a, th, var, field) @ cho_solve(cf, y, check_finite=False)
    return P.reshape(nc, -1).T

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
    return cc, x, y, test, train, F, fine_of(cc, x, y), np.where(ok)[0], Texp
SS = np.zeros((len(ALL), 1280, 3)); SN = np.zeros((len(ALL), 1280))
for i, f in enumerate(ALL):
    cc, x, y, test, train, F, fine, _, _ = load(f); Fc = F[train] - F[train].mean(0)
    SN[i] = np.bincount(fine[train], minlength=1280)
    for j in range(3): SS[i, :, j] = np.bincount(fine[train], Fc[:, j], 1280)
SSt, SNt = SS.sum(0), SN.sum(0)
print('setup %.0f s' % (time.time() - t0), flush=True)
res = []
TH4 = {}
for g4 in glob.glob('out/gp4_[0-9]*.npy'):
    for q in np.load(g4, allow_pickle=True): TH4[q['name']] = q
NFIT = 1500
FREE = ['sC', 'sG', 'sn0', 'sQ', 'sS', 'lS']
def fit6(a, Y, th4, field):
    """free FREE on up to NFIT points (all, for most exposures), the rest fixed at gp4's W4 values"""
    if len(Y) > NFIT: k = np.random.default_rng(len(Y)).choice(len(Y), NFIT, replace=False); a = sub(a, k); Y = Y[k]
    G = Geo(a, a); y = Y.T.ravel(); v = y.var(); nm = NAMES['W6']
    th = np.concatenate([th4, np.log([v/30, v/10, 3.])]); fr = np.array([n in FREE for n in nm])
    th[nm.index('sC')] = max(th[nm.index('sC')], np.log(v/100)); th[nm.index('sG')] = max(th[nm.index('sG')], np.log(v/3000))
    b = [(np.log(0.3), np.log(15)) if n == 'lS' else (np.log(v) - 14, np.log(v) + 3) for n in nm if n in FREE]
    def f(x): t = th.copy(); t[fr] = x; return nll(t, G, a, y, 'W6', field)
    r = minimize(f, th[fr], method='L-BFGS-B', bounds=b, options=dict(maxiter=40))
    th[fr] = r.x; return th
for f in ALL[TASK::NT]:
    te = time.time(); ia = ALL.index(f); name = int(f.split('-')[-1][:-4]); ie = pos[name]
    rng = np.random.default_rng(name + 1)
    cc, x, y, test, train, F, fine, rows, Texp = load(f)
    S = (SSt - SS[ia])/np.maximum(SNt - SN[ia], 1)[:, None]
    U = uv(cc, x, y); r_all = F - S[fine]
    cand = np.where((night == night[ie]) & (np.arange(len(names)) != ie) & (bnd[1:] - bnd[:-1] >= 30))[0]
    nb = cand[np.argsort(abs(mjd[cand] - mjd[ie]))[:NNB]]
    NB = [nb_field(i, rng) for i in nb[:1]]
    nbs = dict(U=np.concatenate([q[0] for q in NB]), c=np.concatenate([q[2] for q in NB]), f=np.concatenate([q[3] for q in NB]),
               t=np.concatenate([np.full(len(q[0]), (mjd[i] - mjd[ie])*1440) for q, i in zip(NB, nb)]),
               g=np.concatenate([np.full(len(q[0]), k + 1) for k, q in enumerate(NB)]))
    nbF = np.concatenate([q[1] for q in NB])
    ts = dict(U=U[test], c=cc[test], f=fine[test], t=np.zeros(test.sum()), g=np.zeros(test.sum(), int))
    out = dict(name=str(name), nb_dt=(mjd[nb] - mjd[ie])*1440)
    # FP: PSFEx + fp6 correction, in this script's frame and units; stars the correction file lacks fall back to PSFEx
    zf = np.load(f); bp = zf['box_pha'][rows]; FPraw = bp[:, :3].copy()
    j = np.where(CF_exp == name)[0][0]; sel = CF['exp'] == j; full = np.full((len(zf['c_ccd']), 3), np.nan)
    full[CF['row'][sel]] = np.stack([CF['model_g1'][sel], CF['model_g2'][sel], CF['model_T'][sel]], 1)
    fpm = full[rows]; miss = ~np.isfinite(fpm).all(1); fpm[miss] = FPraw[miss]
    m1, m2 = rot(fpm[:, 0], fpm[:, 1], cc); FPf = np.stack([m1, m2, fpm[:, 2]/Texp - 1], 1)
    out['FP'] = FPf[test]; out['fp_missing'] = int(miss.sum())
    u01 = rng.random(len(cc))
    for fr in FR:
        tr = train & (u01 < fr) & (abs(r_all[:, 2] - np.median(r_all[train, 2])) < 0.3); tag = '%g' % fr
        mu = r_all[tr].mean(0); r = r_all - mu
        cur = dict(U=U[tr], c=cc[tr], f=fine[tr], t=np.zeros(tr.sum()), g=np.zeros(tr.sum(), int))
        jobs = [('W6', cur, r[tr])]
        if False:   # GP on the residual of the corrected PSFEx (no modes: the MegaCam thread finds them noise on top of PSFEx)
            rf = F - FPf; mf = rf[tr].mean(0); jobs.append(('FPG', cur, rf[tr] - mf))
        for var, a, Y in jobs:
            P = np.zeros((test.sum(), 3)); TH = {}
            for field, cols in (('e', [0, 1]), ('t', [2])):
                th = fit6(a, Y[:, cols], TH4[str(name)]['th_W4_1'][field], field); TH[field] = th
                P[:, cols] = pred(a, Y[:, cols], ts, th, var, field)
            base = FPf[test] + mf if var == 'FPG' else (S[fine] + mu)[test]
            out['%s_%s' % (var, tag)] = base + P; out['th_%s_%s' % (var, tag)] = TH
    res.append(out)
    th = dict(zip(NAMES['W6'], np.exp(out['th_W6_1']['e'])))
    print(name, 'W6 e: sC %.1e sG %.1e sQ %.1e sS %.1e lS %.2f sn0 %.1e | sP %.1e lP %.1f' % tuple(th[k] for k in ('sC', 'sG', 'sQ', 'sS', 'lS', 'sn0', 'sP', 'lP')),
          'n %d %.0f s' % (train.sum(), time.time() - te), flush=True)
np.save('out/gp6_%d.npy' % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
