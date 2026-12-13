"""A PSF model that borrows strength across exposures: a joint Gaussian process over this exposure's training stars and
the reserve stars of its six nearest exposures in time (same night, production v2.0.0 stars_flat), with
    k((x,i),(x',j)) = sP^2 m(|x-x'|/lP) exp(-|t_i - t_j|/tau) + [i=j] sF^2 m(|x-x'|/lF) + [same star] sn_i^2
m = Matern-5/6. The first term is the drifting instrument shared between exposures (persistence measured in
ana_cross.py: about 0.8 at zero lag, decaying on tau ~ 170 min), the second the part new in each exposure.
Each exposure's field is (e1, e2, t) minus its own static map and its own mean (fit5: leave-one-out map from gp.py's
recipe; stars_flat: coh.py's map). Hyperparameters per component by maximum marginal likelihood on a subsample.
Predicts at the held-out stars of the 140 fit5 exposures; training stars thinned to f = 1, 0.25, 0.1.
  python gp2.py ntask task -> out/gp2_<task>.npy  (keys NB+GP_<f>, th_NB_<f>; score with score_gp.py)
"""
import sys, os, glob, time, numpy as np
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
FR = (1.0, 0.25, 0.1); NNB = 6; NPER = 400; TAU = 170.; NHYP_CUR, NHYP_NB = 600, 150
MF = '/project/6001537/cmurray/megacam_fp_psf/'
fp = np.load(MF + 'out/fp.npz'); coef = fp['coef']; J = coef[:, :, 1:]
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt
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

# stars_flat, for the neighbours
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
    F -= F.mean(0)
    A3 = np.stack([np.ones_like(x), x/1000, y/1000], 1); U = np.stack([(A3*coef[cc, 0]).sum(1), (A3*coef[cc, 1]).sum(1)], 1)
    if len(F) > NPER: k = rng.choice(len(F), NPER, replace=False); U, F = U[k], F[k]
    return U, F

def kfull(Ua, ta, ga, Ub, tb, gb, th):
    """ga/gb: exposure id per star (0 = current). th = log(sP2, lP, sF2, lF, sn_cur2, sn_nb2)"""
    sP, lP, sF, lF = np.exp(th[:4])
    r = np.sqrt(((Ua[:, None, :] - Ub[None, :, :])**2).sum(-1))
    K = sP*mat(r/lP)*np.exp(-abs(ta[:, None] - tb[None, :])/TAU) + sF*mat(r/lF)*(ga[:, None] == gb[None, :])
    return K
def noise(g, th): return np.where(g == 0, np.exp(th[4]), np.exp(th[5]))
def nll(th, U, t, g, y):
    K = kfull(U, t, g, U, t, g, th) + np.diag(noise(g, th) + 1e-12)
    try: cf = cho_factor(K, lower=True)
    except np.linalg.LinAlgError: return 1e10
    return 0.5*y @ cho_solve(cf, y) + np.log(np.diag(cf[0])).sum()
def fit(U, t, g, y, rng):
    i0 = np.where(g == 0)[0]; i1 = np.where(g != 0)[0]
    k = np.concatenate([rng.choice(i0, min(NHYP_CUR, len(i0)), replace=False),
                        np.concatenate([rng.choice(np.where(g == gg)[0], min(NHYP_NB, (g == gg).sum()), replace=False) for gg in np.unique(g[i1])])])
    v = y.var(); best = None
    for th0 in (np.log([v/4, 10, v/8, 3, v/2, v/2]), np.log([v/4, 40, v/8, 1, v/2, v/2])):
        r = minimize(nll, th0, args=(U[k], t[k], g[k], y[k]), method='L-BFGS-B', options=dict(maxiter=80),
                     bounds=[(np.log(v) - 12, np.log(v) + 3), (np.log(0.5), np.log(300)), (np.log(v) - 12, np.log(v) + 3),
                             (np.log(0.3), np.log(100)), (np.log(v) - 12, np.log(v) + 1), (np.log(v) - 12, np.log(v) + 1)])
        if best is None or r.fun < best.fun: best = r
    return best.x
def pred(U, t, g, y, Us, ts, th):
    K = kfull(U, t, g, U, t, g, th) + np.diag(noise(g, th) + 1e-12); cf = cho_factor(K, lower=True)
    return kfull(Us, ts, np.zeros(len(Us), int), U, t, g, th) @ cho_solve(cf, y)

# fit5 current exposures; static map leave-one-out exactly as gp.py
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
    rng = np.random.default_rng(name)
    cc, x, y, test, train, F, fine = load(f)
    S = (SSt - SS[ia])/np.maximum(SNt - SN[ia], 1)[:, None]
    A3 = np.stack([np.ones_like(x), x/1000, y/1000], 1); U = np.stack([(A3*coef[cc, 0]).sum(1), (A3*coef[cc, 1]).sum(1)], 1)
    cand = np.where((night == night[ie]) & (np.arange(len(names)) != ie) & (bnd[1:] - bnd[:-1] >= 30))[0]
    nb = cand[np.argsort(abs(mjd[cand] - mjd[ie]))[:NNB]]
    NBU, NBF, NBT, NBG = [], [], [], []
    for k, i in enumerate(nb):
        u_, f_ = nb_field(i, rng); NBU.append(u_); NBF.append(f_); NBT.append(np.full(len(u_), (mjd[i] - mjd[ie])*1440)); NBG.append(np.full(len(u_), k + 1))
    NBU, NBF, NBT, NBG = map(np.concatenate, (NBU, NBF, NBT, NBG))
    out = dict(name=str(name), nb_dt=(mjd[nb] - mjd[ie])*1440, n_nb=len(NBU))
    u01 = rng.random(len(cc))
    for fr in FR:
        tr = train & (u01 < fr); tag = '%g' % fr
        r = F - S[fine]; mu = r[tr].mean(0); r = r - mu
        Ua = np.concatenate([U[tr], NBU]); ta = np.concatenate([np.zeros(tr.sum()), NBT]); ga = np.concatenate([np.zeros(tr.sum(), int), NBG])
        P = np.zeros((test.sum(), 3)); TH = np.zeros((3, 6))
        for j in range(3):
            ya = np.concatenate([r[tr, j], NBF[:, j]])
            th = fit(Ua, ta, ga, ya, rng); TH[j] = th
            P[:, j] = pred(Ua, ta, ga, ya, U[test], np.zeros(test.sum()), th)
        out['NB+GP_' + tag] = (S[fine] + mu)[test] + P; out['th_NB_' + tag] = TH
    res.append(out)
    print(name, 'nb dt', np.round(out['nb_dt'], 1).tolist(), 'th(e1) lP %.1f lF %.1f sP/sF %.2f' % (np.exp(out['th_NB_1'][0, 1]), np.exp(out['th_NB_1'][0, 3]),
          np.exp(out['th_NB_1'][0, 0] - out['th_NB_1'][0, 2])), '%.0f s' % (time.time() - te), flush=True)
np.save('out/gp2_%d.npy' % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
