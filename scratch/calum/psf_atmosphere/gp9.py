"""gp9: a GP on top of the build thread's 0.7-px PSFEx refit (p07Ap), for a like-for-like 'GP on PSFEx-0.7' against p07Ap.

gp8 is a whole-field model (stacked focal-plane mean + GP + magnitude curve), not a correction to any PSFEx. Both threads
measure stars and models identically (sky-frame HSM on the same SExtractor vignettes; star moments agree to 1e-9), so
the base here is simply p07Ap from the build thread's stack2 row of each star. The GP is fitted, per exposure, to
star - p07Ap on training stars only (not c_test), with S/N-weighted noise as gp7/gp8 and NO magnitude curve. Kernels:
  P7   Matern-5/6 + per-CCD constant + per-CCD gradient   (no wavefront modes: on a PSFEx residual they are noise)
  P7M  the same plus the 10/3 wavefront modes of gp8
Training stars are stack2's own (its reserve rows and p07Ap's training rows t_*, the same HSM), minus any within
0.5\" of one of this thread's held-out stars, with peak < 2e4 (p07Ap's own sample cut). The GP sees p07Ap's in-sample
residuals on its training rows; PSFEx's self-fit on single stars is small (gp-psf-model-against-psfex). Output at held-out stars
with a stack2 row: srow (stack2 row index), sky_P7 / sky_P7M as (g1, g2, T) in stack2's units, ready to compare with
p07Ap at the same rows.
  python gp9.py ntask task -> out/gp9_<task>.npy
"""
import sys, glob, time, numpy as np
from scipy.special import kv, gamma
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial import cKDTree
t0 = time.time()
NT, TASK = int(sys.argv[1]), int(sys.argv[2])
NH = 450; NMAX = 3500
MF = '/project/6001537/cmurray/megacam_fp_psf/'
coef = np.load(MF + 'out/fp.npz')['coef']; J = coef[:, :, 1:]
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt
CEN = np.stack([coef[:, 0] @ np.array([1, 1.024, 2.306]), coef[:, 1] @ np.array([1, 1.024, 2.306])], 1)
NU = 5/6
_lr = np.linspace(np.log(1e-5), np.log(60), 4000); _m = (2**(1 - NU)/gamma(NU))*np.exp(_lr)**NU*kv(NU, np.exp(_lr))
def mat(r): return np.interp(np.log(np.maximum(r, 1e-5)), _lr, _m, right=0.)
def rot(e1, e2, cc, inv=False):
    Jc = J[cc]; Jc = np.swapaxes(Jc, 1, 2) if inv else Jc
    m = np.zeros((len(e1), 2, 2)); m[:, 0, 0] = 1 + e1; m[:, 1, 1] = 1 - e1; m[:, 0, 1] = m[:, 1, 0] = e2
    mp = np.einsum('nij,njk,nlk->nil', Jc, m, Jc); tr = mp[:, 0, 0] + mp[:, 1, 1]
    return (mp[:, 0, 0] - mp[:, 1, 1])/tr, 2*mp[:, 0, 1]/tr
def fine_of(cc, x, y): return cc*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7)
def uv(cc, x, y):
    A3 = np.stack([np.ones_like(x), x/1000, y/1000], 1); return np.stack([(A3*coef[cc, 0]).sum(1), (A3*coef[cc, 1]).sum(1)], 1)

KE, KT = 10, 3
WM = np.load('out/wmodes.npz'); VE = WM['e_V'][:, :KE].astype(float); LE = WM['e_w'][:KE]; VT = WM['t_V'][:, :KT].astype(float); LT = WM['t_w'][:KT]
class Geo:
    def __init__(s, a, b):
        s.r = np.sqrt(((a['U'][:, None, :] - b['U'][None, :, :])**2).sum(-1))
        s.sc = (a['c'][:, None] == b['c'][None, :]).astype(float)
        ua, ub = a['U'] - CEN[a['c']], b['U'] - CEN[b['c']]
        s.dot = s.sc*(ua @ ub.T)
def phi(a, field):
    if field == 'e': return np.concatenate([VE[a['f']], VE[1280 + a['f']]], 0)
    return VT[a['f']]
NAMES = {'P7': ['sP', 'lP', 'sC', 'sG', 'sn0', 'sk'], 'P7M': ['sP', 'lP', 'sC', 'sG', 'sM', 'sn0', 'sk']}
def kern(G, a, b, th, var, field):
    p = dict(zip(NAMES[var], np.exp(th))); nc = 2 if field == 'e' else 1
    K = np.kron(np.eye(nc), p['sP']*mat(G.r/p['lP']) + G.sc*p['sC'] + p['sG']*G.dot)
    if 'sM' in p: K = K + p['sM']*(phi(a, field)*(LE if field == 'e' else LT)) @ phi(b, field).T
    return K
def noise(a, th, var, field):
    p = dict(zip(NAMES[var], np.exp(th))); return np.tile(p['sn0'] + p['sk']*a['q'], 2 if field == 'e' else 1)
def nll(th, G, a, y, var, field):
    K = kern(G, a, a, th, var, field) + np.diag(noise(a, th, var, field) + 1e-12)
    try: cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError: return 1e10
    return 0.5*y @ cho_solve(cf, y, check_finite=False) + np.log(np.diag(cf[0])).sum()
def sub(a, k): return {kk: v[k] for kk, v in a.items()}
def fit(a, Y, var, field, rng):
    k = rng.choice(len(Y), min(NH, len(Y)), replace=False); A = sub(a, k); G = Geo(A, A); y = Y[k].T.ravel(); v = y.var()
    th0 = {'sP': v/3, 'lP': 30, 'sC': v/10, 'sG': v/300, 'sM': 1., 'sn0': v/20, 'sk': v/2}
    bnds = {'lP': (0.5, 300), 'sM': (1e-3, 30)}
    th = np.log([th0[n] for n in NAMES[var]])
    b = [tuple(np.log(bnds[n])) if n in bnds else (np.log(v) - 14, np.log(v) + 3) for n in NAMES[var]]
    return minimize(nll, th, args=(G, A, y, var, field), method='L-BFGS-B', bounds=b, options=dict(maxiter=60)).x
def pred(a, Y, s, th, var, field):
    y = Y.T.ravel(); nc = Y.shape[1]
    K = kern(Geo(a, a), a, a, th, var, field) + np.diag(noise(a, th, var, field) + 1e-12); cf = cho_factor(K, lower=True, check_finite=False)
    return (kern(Geo(s, a), s, a, th, var, field) @ cho_solve(cf, y, check_finite=False)).reshape(nc, -1).T

ALL = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
res = []
for f in ALL[TASK::NT]:
    te = time.time(); name = int(f.split('-')[-1][:-4]); rng = np.random.default_rng(name + 9)
    sf = '/scratch/cmurray/psf_improved/stack2/exp-%d.npz' % name
    if not glob.glob(sf): print(name, 'no stack2 file'); continue
    z = np.load(f)
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    sb = z['all_sel_box'][meas]; s, m = z['star'], z['box_pha']
    ok = np.isfinite(s).all(1) & np.isfinite(m).all(1) & (s[:, 2] > 0) & (m[:, 2] > 0) & sb
    rows = np.where(ok)[0]; cc = z['c_ccd'][ok].astype(int); x, y = z['c_XWIN_IMAGE'][ok], z['c_YWIN_IMAGE'][ok]
    test = z['c_test'][ok]; Texp = np.median(s[ok, 2][~test])
    se1, se2 = rot(s[ok, 0], s[ok, 1], cc); F = np.stack([se1, se2, s[ok, 2]/Texp - 1], 1)
    snr = z['c_SNR_WIN'][ok].astype(float); q_all = 1/np.maximum(snr, 1)**2
    # held-out stars: my c_test stars with a stack2 row (base = p07Ap there; same measurement and frame as F)
    w = np.load(sf); p7 = w['p07Ap'][:, :3].astype(float)
    good = np.isfinite(p7).all(1) & (p7[:, 2] > 0)
    gi = np.flatnonzero(good); ra, de = z['c_XWIN_WORLD'][rows], z['c_YWIN_WORLD'][rows]; cd = np.cos(np.radians(np.median(de)))
    dd, j = cKDTree(np.c_[w['XWIN_WORLD'][gi]*cd, w['YWIN_WORLD'][gi]]).query(np.c_[ra*cd, de], distance_upper_bound=0.5/3600)
    hit = np.isfinite(dd); srow = np.full(len(rows), -1); srow[hit] = gi[j[hit]]
    ts_k = hit & test; q = p7[srow[ts_k]]
    b1, b2 = rot(q[:, 0], q[:, 1], cc[ts_k]); base_ts = np.c_[b1, b2, q[:, 2]/Texp - 1]
    # training stars: all of stack2's stars (its reserve rows and p07Ap's own training rows), minus any within 0.5" of
    # one of my held-out stars, peak < 2e4 as p07Ap's sample
    P = {k: np.concatenate([w[k], w['t_' + k]]) for k in ('ccd', 'XWIN_IMAGE', 'YWIN_IMAGE', 'XWIN_WORLD', 'YWIN_WORLD', 'SNR_WIN', 'peak')}
    st = np.concatenate([w['star'][:, :3], w['t_star'][:, :3]]).astype(float); pb = np.concatenate([p7, w['t_p07Ap'][:, :3].astype(float)])
    tpos = np.c_[ra[test]*cd, de[test]]; pos_all = np.c_[P['XWIN_WORLD']*cd, P['YWIN_WORLD']]
    near = np.isfinite(cKDTree(tpos).query(pos_all, distance_upper_bound=0.5/3600)[0])
    dup = np.zeros(len(st), bool); nm = len(w['star'])     # a training row that repeats a main row
    dup[nm:] = np.isfinite(cKDTree(pos_all[:nm]).query(pos_all[nm:], distance_upper_bound=0.2/3600)[0])
    use = ~near & ~dup & (P['peak'] < 2e4) & np.isfinite(st).all(1) & np.isfinite(pb).all(1) & (st[:, 2] > 0) & (pb[:, 2] > 0)
    tc = P['ccd'][use].astype(int); s1, s2 = rot(st[use, 0], st[use, 1], tc); p1, p2 = rot(pb[use, 0], pb[use, 1], tc)
    rf = np.c_[s1 - p1, s2 - p2, (st[use, 2] - pb[use, 2])/Texp]
    keep = (abs(rf[:, 2] - np.median(rf[:, 2])) < 0.3) & (np.hypot(rf[:, 0], rf[:, 1]) < 0.15)
    tc, rf = tc[keep], rf[keep]; tx, ty = P['XWIN_IMAGE'][use][keep].astype(float), P['YWIN_IMAGE'][use][keep].astype(float)
    tq = 1/np.maximum(P['SNR_WIN'][use][keep].astype(float), 1)**2
    if len(rf) > NMAX:     # memory: the prediction solve is (2n)^2
        k = np.sort(rng.choice(len(rf), NMAX, replace=False)); tc, rf, tx, ty, tq = tc[k], rf[k], tx[k], ty[k], tq[k]
    tr = np.ones(len(rf), bool)
    U = uv(cc, x, y); fine = fine_of(cc, x, y); Ut, ft = uv(tc, tx, ty), fine_of(tc, tx, ty)
    mf = rf[tr].mean(0); Y = rf[tr] - mf
    cur = dict(U=Ut, c=tc, f=ft, q=tq/np.median(tq))
    ts = dict(U=U[ts_k], c=cc[ts_k], f=fine[ts_k], q=np.zeros(ts_k.sum()))
    out = dict(name=str(name), row=rows[ts_k], srow=srow[ts_k], base=base_ts, n_train=int(tr.sum()),
               n_near_test=int(near.sum()), n_test=int(ts_k.sum()))
    for var in ('P7', 'P7M'):
        P = np.zeros((ts_k.sum(), 3)); TH = {}
        for field, cols in (('e', [0, 1]), ('t', [2])):
            th = fit(cur, Y[:, cols], var, field, rng); TH[field] = th
            P[:, cols] = pred(cur, Y[:, cols], ts, th, var, field)
        mine = base_ts + mf + P; out[var] = mine; out['th_' + var] = TH
        g1, g2 = rot(mine[:, 0], mine[:, 1], cc[ts_k], inv=True); out['sky_' + var] = np.c_[g1, g2, (mine[:, 2] + 1)*Texp]
    res.append(out)
    print(name, 'train %d (dropped near test %d) test %d' % (out['n_train'], out['n_near_test'], out['n_test']),
          'P7 e lP %.1f sP %.1e sn0 %.1e sk %.1e' % tuple(np.exp(out['th_P7']['e'])[[1, 0, 4, 5]]), '%.0f s' % (time.time() - te), flush=True)
np.save('out/gp9_%d.npy' % TASK, np.array(res, dtype=object), allow_pickle=True)
print('done %.0f s' % (time.time() - t0))
