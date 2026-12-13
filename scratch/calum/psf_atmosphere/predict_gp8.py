"""gp8's model (W8: S/N-weighted GP on the current exposure, no neighbours; NB8 is the same to 1%) evaluated at any
positions, for the galaxy rho/tau test with the build thread.

Input (the build thread's format): one npz with per-epoch arrays exp (EXP_ID), ccd (0-based CCD_NB), x, y (chip pixels,
SExtractor 1-based XWIN/YWIN_IMAGE convention) and gal (index into its galaxy list). Output: the same rows with e1, e2
(reduced shear, sky frame, HSM convention as stack2) and T (arcsec^2) of the model, and ok (False where the exposure has
no gp8 fit). The hyperparameters are gp8's own (out/gp8_*.npy, th_W8_1); the training set, static map and exposure mean
are rebuilt exactly as gp8.py builds them.
Size: gp8 fits star size with the magnitude curve removed, so its prediction is the PSF size of a population-mean star.
T here is that (no curve); T_mag is the curve evaluated at mag if the input has a 'mag' array. What size a galaxy should
get is the PSF lead's question, so both are given.
  python predict_gp8.py IN.npz OUT.npz [ntask task]
  python predict_gp8.py --check [ntask task]   (predict at gp8's held-out stars; must reproduce W8_1)
"""
import sys, glob, numpy as np
from scipy.special import kv, gamma
from scipy.linalg import cho_factor, cho_solve
CHECK = sys.argv[1] == '--check'
args = sys.argv[2:] if CHECK else sys.argv[3:]
NT, TASK = (int(args[0]), int(args[1])) if args else (1, 0)
MF = '/project/6001537/cmurray/megacam_fp_psf/'
coef = np.load(MF + 'out/fp.npz')['coef']; J = coef[:, :, 1:]
_U, _s, _Vt = np.linalg.svd(J); J = _U @ _Vt
CEN = np.stack([coef[:, 0] @ np.array([1, 1.024, 2.306]), coef[:, 1] @ np.array([1, 1.024, 2.306])], 1)
MAGC = np.load('out/magcurve.npz')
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
NAMES = ['sP', 'lP', 'sC', 'sG', 'sM', 'sn0', 'sk']           # gp8's W4 kernel
class Geo:
    def __init__(s, a, b):
        s.r = np.sqrt(((a['U'][:, None, :] - b['U'][None, :, :])**2).sum(-1))
        s.sc = (a['c'][:, None] == b['c'][None, :]).astype(float)
        ua, ub = a['U'] - CEN[a['c']], b['U'] - CEN[b['c']]
        s.dot = s.sc*(ua @ ub.T)
def phi(a, field):
    if field == 'e': return np.concatenate([VE[a['f']], VE[1280 + a['f']]], 0)
    return VT[a['f']]
def kern(G, a, b, th, field):
    p = dict(zip(NAMES, np.exp(th))); nc = 2 if field == 'e' else 1
    K = np.kron(np.eye(nc), p['sP']*mat(G.r/p['lP']) + G.sc*p['sC'] + p['sG']*G.dot)
    return K + p['sM']*(phi(a, field)*(LE if field == 'e' else LT)) @ phi(b, field).T
def pred(a, Y, s, th, field):
    p = dict(zip(NAMES, np.exp(th))); y = Y.T.ravel(); nc = Y.shape[1]
    K = kern(Geo(a, a), a, a, th, field) + np.diag(np.tile(p['sn0'] + p['sk']*a['q'], nc) + 1e-12)
    cf = cho_factor(K, lower=True, check_finite=False)
    return (kern(Geo(s, a), s, a, th, field) @ cho_solve(cf, y, check_finite=False)).reshape(nc, -1).T

ALL = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
def load(f):    # gp8.load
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
    snr = z['c_SNR_WIN'][ok].astype(float)
    cm = np.interp(z['c_MAG_AUTO'][ok], MAGC['mag'], MAGC[curve_key(f)][:, 2])
    F[:, 2] -= cm
    return cc, x, y, test, train, F, fine_of(cc, x, y), Texp, snr, cm
def curve_key(f): return 'c_for_%s' % ('odd' if int(f.split('-')[-1][:-4]) % 2 else 'even')
SS = np.zeros((len(ALL), 1280, 3)); SN = np.zeros((len(ALL), 1280))
for i, f in enumerate(ALL):
    cc, x, y, test, train, F, fine, _, _, _ = load(f); Fc = F[train] - F[train].mean(0)
    SN[i] = np.bincount(fine[train], minlength=1280)
    for j in range(3): SS[i, :, j] = np.bincount(fine[train], Fc[:, j], 1280)
SSt, SNt = SS.sum(0), SN.sum(0)
TH = {}
for f in glob.glob('out/gp8_[0-9]*.npy'):
    for r in np.load(f, allow_pickle=True): TH[int(r['name'])] = r

def model_at(E, tcc, tx, ty):
    """W8 at points (tcc 0-based, tx, ty 1-based chip pixels) of exposure E, in gp8's frame (e1, e2, t) and as sky
    (g1, g2, T); also Texp and the curve key"""
    f = [g for g in ALL if int(g.split('-')[-1][:-4]) == E][0]; ia = ALL.index(f)
    cc, x, y, test, train, F, fine, Texp, snr, cm = load(f); q_all = 1/np.maximum(snr, 1)**2
    S = (SSt - SS[ia])/np.maximum(SNt - SN[ia], 1)[:, None]
    r_all = F - S[fine]
    tr = train & (abs(r_all[:, 2] - np.median(r_all[train, 2])) < 0.3)      # gp8 with FR = 1
    mu = r_all[tr].mean(0); r = r_all - mu
    cur = dict(U=uv(cc[tr], x[tr], y[tr]), c=cc[tr], f=fine[tr], q=q_all[tr]/np.median(q_all[tr]))
    tf = fine_of(tcc, tx, ty); ts = dict(U=uv(tcc, tx, ty), c=tcc, f=tf, q=np.zeros(len(tcc)))
    th = TH[E]['th_W8_1']; P = np.zeros((len(tcc), 3))
    for field, cols in (('e', [0, 1]), ('t', [2])):
        P[:, cols] = pred(cur, r[tr][:, cols], ts, th[field], field)
    W = S[tf] + mu + P
    g1, g2 = rot(W[:, 0], W[:, 1], tcc, inv=True)
    return W, np.c_[g1, g2, (W[:, 2] + 1)*Texp], Texp, curve_key(f), (cc, x, y, test, cm)

if CHECK:
    worst = 0.
    for E in sorted(TH)[TASK::NT]:
        f = [g for g in ALL if int(g.split('-')[-1][:-4]) == E][0]
        cc, x, y, test, train, F, fine, Texp, snr, cm = load(f)
        W, sky, _, _, _ = model_at(E, cc[test], x[test].astype(float), y[test].astype(float))
        d = abs(W + np.c_[0*cm[test], 0*cm[test], cm[test]] - TH[E]['W8_1']).max(); worst = max(worst, d)
        print(E, 'n %d  max |W8 - gp8 W8_1| %.2e' % (test.sum(), d), flush=True)
    print('worst %.2e' % worst)
    sys.exit()

z = np.load(sys.argv[1]); exp = z['exp'].astype(np.int64)
out = {k: np.full(len(exp), np.nan) for k in ('e1', 'e2', 'T', 'T_mag')}; out['ok'] = np.zeros(len(exp), bool)
for E in np.unique(exp)[TASK::NT]:
    k = np.flatnonzero(exp == E)
    if E not in TH: continue
    W, sky, Texp, ck, _ = model_at(int(E), z['ccd'][k].astype(int), z['x'][k].astype(float), z['y'][k].astype(float))
    out['e1'][k], out['e2'][k], out['T'][k] = sky.T; out['ok'][k] = True
    if 'mag' in z.files: out['T_mag'][k] = sky[:, 2] + Texp*np.interp(z['mag'][k], MAGC['mag'], MAGC[ck][:, 2])
out.update(exp=exp, ccd=z['ccd'], x=z['x'], y=z['y'], gal=z['gal'])
np.savez_compressed(sys.argv[2] if NT == 1 else sys.argv[2].replace('.npz', '_%d.npz' % TASK), **out)
print('done: %d of %d rows predicted' % (out['ok'].sum(), len(exp)))
