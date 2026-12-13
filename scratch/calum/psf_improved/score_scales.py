"""rho1 by the lead's scales for every star-stage branch, and the atmosphere thread's gp8 scored beside them.

  python score_scales.py 'STACK_GLOB' OUT.json [NBOOT]      (STACK_GLOB: stack.py output, e.g. stack2/exp-*.npz)

rho1 = xi+ of the ellipticity residual q = e_star - e_model, same-exposure pairs, in 1-5', 5-10', 10-60' and
60-120'; V = score_stack's same-CCD residual variance. Pairs are same-fold only (stack.py's folds, as score_stack:
across folds a cross-fitted correction carries the other star's noise and fakes a gain). Night-block bootstrap,
the same resamples for every model, so ratios are paired.

Sets: R, R_hi (score_stack's: run 1 reserve stars, peak < 2e4, g-i in range; hi = S/N_WIN > 120), and C, C_hi: the R
stars that are also in the atmosphere thread's held-out test fifth (psf_atmosphere/out/gp_preds_for_megacam.npz),
matched within 0.5". On C the thread's own models are scored in their own measurement (pixel-frame HSM on its
stamps, /scratch/cmurray/starsel/fit5): atm_PX (PSFEx, its base), atm_W8 and atm_NB8 (gp8); each model's gain is
quoted against its own base (mine against r1 or p07Ap, the thread's against atm_PX), on the same stars and pairs.

Ca, Ca_hi: C and C_hi with all pairs, not same-fold, for the models no fold enters (the base PSF models and the
thread's); the fold cut is only needed for my cross-fitted corrections, and costs three quarters of the pairs.
T, T_hi: the thread's own held-out stars, all 85k of them, its three models alone, all pairs (hi: S/N_WIN > 120).
Every comparison is given as a ratio and as a difference (paired bootstrap sd): ratios of near-zero rho1 are noise.
"""
import sys, glob, json, pickle, numpy as np
from scipy.spatial import cKDTree

fs = sorted(glob.glob(sys.argv[1])); OUT = sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 200
D = [dict(np.load(f)) for f in fs]
models = [k for k in D[0] if D[0][k].ndim == 2 and D[0][k].shape[1] == 9 and k != 'star' and not k.startswith('t_')]
for d in D:
    for m in models:
        if m not in d: d[m] = np.full_like(d['star'], np.nan)
keys = ['exp', 'ccd', 'SNR_WIN', 'r1_reserve', 'gi', 'peak', 'XWIN_WORLD', 'YWIN_WORLD', 'star'] + models
A = {k: np.concatenate([d[k] for d in D]) for k in keys}
exps = np.unique(A['exp']); ne = len(exps); ei = np.searchsorted(exps, A['exp'])
_iix = np.concatenate([np.arange(len(d['exp'])) for d in D])
FOLD = ((A['exp'] * 1000003 + _iix * 7919) % 2147483647) % 4          # stack.py's folds, as score_stack
n = len(A['exp'])

# residuals per model: (q1, q2, dT)
RES = {}
st = A['star'].astype(float)
for m in models:
    M = A[m].astype(float)
    RES[m] = (st[:, 0] - M[:, 0], st[:, 1] - M[:, 1], (st[:, 2] - M[:, 2]) / st[:, 2])

# ---- the atmosphere thread's predictions on its held-out stars, matched to ours
P = np.load('/project/6001537/cmurray/psf_atmosphere/out/gp_preds_for_megacam.npz')
AM = ['PX', 'W8', 'NB8']
for k in AM: RES['atm_' + k] = tuple(np.full(n, np.nan) for _ in range(3))
matched = np.zeros(n, bool); nmatch = {}
for e in np.unique(P['expnum']):
    mine = np.flatnonzero(A['exp'] == e)
    ff = glob.glob('/scratch/cmurray/starsel/fit5/fit-%d*.npz' % e)
    if len(mine) == 0 or not ff: continue
    z = np.load(ff[0]); sel = np.flatnonzero(P['expnum'] == e); row = P['row'][sel]
    ra, de = z['c_XWIN_WORLD'][row], z['c_YWIN_WORLD'][row]; s = z['star'][row]
    cd = np.cos(np.radians(de.mean()))
    dd, j = cKDTree(np.c_[ra * cd, de]).query(np.c_[A['XWIN_WORLD'][mine] * cd, A['YWIN_WORLD'][mine]], distance_upper_bound=0.5 / 3600)
    h = np.isfinite(dd); i = mine[h]; j = j[h]
    matched[i] = True; nmatch[int(e)] = int(h.sum())
    for k in AM:
        g1, g2, T = P[k + '_g1'][sel][j], P[k + '_g2'][sel][j], P[k + '_T'][sel][j]
        r = RES['atm_' + k]
        r[0][i] = s[j, 0] - g1; r[1][i] = s[j, 1] - g2; r[2][i] = (s[j, 2] - T) / s[j, 2]
print('atmosphere predictions matched on', len(nmatch), 'exposures,', matched.sum(), 'stars', flush=True)

gi = A['gi'].astype(float)
use = (A['peak'] < 2e4) & (~np.isfinite(gi) | ((gi > 0) & (gi < 3.5)))
good = np.isfinite(st[:, :3]).all(1) & (st[:, 2] > 0)
R = A['r1_reserve'].astype(bool) & use & good; hi = A['SNR_WIN'] > 120
SETS = {'R': R, 'R_hi': R & hi, 'C': R & matched, 'C_hi': R & hi & matched}
ALL = models + ['atm_' + k for k in AM]

# ---- night-block bootstrap (as score_stack)
rng = np.random.default_rng(1)
_E = pickle.load(open('/project/6001537/cmurray/psf_report/out/maps.pkl', 'rb'))['exp']
_nm = {int(str(x).rstrip('p')): i for i, x in enumerate(_E['names'])}
_night = np.array([_E['night'][_nm[int(e)]] if int(e) in _nm else -1 - k for k, e in enumerate(exps)])
_un, _ni = np.unique(_night, return_inverse=True); _nn = len(_un)
BOOT = np.array([np.bincount(rng.integers(0, _nn, _nn), minlength=_nn)[_ni] for _ in range(NB)], float)

BINS = np.array([1., 5., 10., 60., 120.]); BN = ['1-5', '5-10', '10-60', '60-120']; nb = len(BN)
X = np.c_[np.cos(np.radians(A['YWIN_WORLD'])) * np.cos(np.radians(A['XWIN_WORLD'])),
          np.cos(np.radians(A['YWIN_WORLD'])) * np.sin(np.radians(A['XWIN_WORLD'])), np.sin(np.radians(A['YWIN_WORLD']))]
def pairs(mask, samefold=True, X=X, ei=ei, FOLD=FOLD):
    I, J, B = [], [], []
    for e in range(ne):
        k = np.flatnonzero(mask & (ei == e))
        if len(k) < 2: continue
        Pp = cKDTree(X[k]).query_pairs(2 * np.sin(np.radians(BINS[-1] / 60) / 2), output_type='ndarray')
        if len(Pp) == 0: continue
        a, b = k[Pp[:, 0]], k[Pp[:, 1]]
        d = np.degrees(2 * np.arcsin(np.linalg.norm(X[a] - X[b], axis=1) / 2)) * 60
        bb = np.searchsorted(BINS, d) - 1; ok = (bb >= 0) & (bb < nb) & ((FOLD[a] == FOLD[b]) | (not samefold))
        I.append(a[ok]); J.append(b[ok]); B.append(bb[ok])
    return np.concatenate(I), np.concatenate(J), np.concatenate(B)


def ratio(num, den):
    """value and bootstrap draws of sum_e num / sum_e den (num, den: (ne, nb) or (ne,))."""
    v = num.sum(0) / den.sum(0)
    b = np.tensordot(BOOT, num, 1) / np.tensordot(BOOT, den, 1)
    return v, b


def score_set(sn, sm, mlist, RES, X, ei, ccd, FOLD, samefold):
    # stars every model in the set can score: for C, mine and the thread's alike
    ok_all = sm.copy()
    for m in mlist:
        ok_all &= np.isfinite(np.vstack(RES[m])).all(0)
    I, J, B = pairs(ok_all, samefold, X, ei, FOLD)
    key = (ei * 64 + ccd.astype(int)) * 4 + (FOLD if samefold else 0)
    out = dict(n=int(ok_all.sum()), n_pairs=np.bincount(B, minlength=nb).tolist(), samefold=samefold, models={}); dr = {}
    for m in mlist:
        q1, q2, dT = RES[m]
        v = q1[I] * q1[J] + q2[I] * q2[J]
        num = np.zeros((ne, nb)); np.add.at(num, (ei[I], B), v)
        den = np.zeros((ne, nb)); np.add.at(den, (ei[I], B), 1.)
        r1v, r1b = ratio(num, den + 1e-300)
        Vn = np.zeros(ne)
        for qc in (q1, q2):
            qc = qc - qc[ok_all].mean()
            s1 = np.bincount(key[ok_all], qc[ok_all], ne * 256); s2 = np.bincount(key[ok_all], qc[ok_all] ** 2, ne * 256)
            Vn += (s1 ** 2 - s2).reshape(ne, 256).sum(1)
        cnt = np.bincount(key[ok_all], minlength=ne * 256).astype(float)
        Vd = (cnt * (cnt - 1)).reshape(ne, 256).sum(1)
        Vv, Vb = ratio(Vn, Vd + 1e-300)
        mse = np.bincount(ei[ok_all], dT[ok_all] ** 2, ne); mn = np.bincount(ei[ok_all], minlength=ne).astype(float)
        Tv, Tb = ratio(mse, mn + 1e-300)
        dr[m] = (r1b, Vb, Tb)
        out['models'][m] = dict(rho1=r1v.tolist(), rho1_sd=r1b.std(0).tolist(), V=float(Vv), V_sd=float(Vb.std()),
                                dT_ms=float(Tv), dT_ms_sd=float(Tb.std()))
    refs = dict(r1='r1', r1_cen='r1_cen', p07Ap='p07Ap', atm_PX='atm_PX')
    for m, o in out['models'].items():
        vs = {}
        for rn in refs:
            if rn not in out['models'] or rn == m: continue
            if m.startswith('atm_') != rn.startswith('atm_'): continue
            a, b = dr[m], dr[rn]
            vs[rn] = dict(rho1_diff=(np.array(o['rho1']) - np.array(out['models'][rn]['rho1'])).tolist(),
                          rho1_diff_sd=(a[0] - b[0]).std(0).tolist(),
                          dT_ms_diff=o['dT_ms'] - out['models'][rn]['dT_ms'], dT_ms_diff_sd=float((a[2] - b[2]).std()),
                          rho1_ratio=(np.array(o['rho1']) / np.array(out['models'][rn]['rho1'])).tolist(),
                          rho1_ratio_sd=(a[0] / b[0]).std(0).tolist(),
                          V_ratio=o['V'] / out['models'][rn]['V'], V_ratio_sd=float((a[1] / b[1]).std()),
                          dT_ms_ratio=o['dT_ms'] / out['models'][rn]['dT_ms'], dT_ms_ratio_sd=float((a[2] / b[2]).std()))
        o['vs'] = vs
        base = 'atm_PX' if m.startswith('atm_') else ('p07Ap' if m.startswith('p07Ap') else 'r1_cen' if m.startswith('r1_cen') else 'r1')
        if base in vs:
            x = vs[base]
            print('%-5s %-14s vs %-7s rho1 diff 1e-7 %s  V x %.3f+-%.3f  dT2 x %.3f+-%.3f' % (sn, m, base, ' '.join(
                '%+.2f+-%.2f' % (1e7 * u, 1e7 * s) for u, s in zip(x['rho1_diff'], x['rho1_diff_sd'])), x['V_ratio'], x['V_ratio_sd'],
                x['dT_ms_ratio'], x['dT_ms_ratio_sd']), flush=True)
    return out


res = dict(n_exp=int(ne), bins_arcmin=BN, n_matched=int(matched.sum()), sets={})
BASE = [m for m in models if '+' not in m]
for sn, sm in SETS.items():
    res['sets'][sn] = score_set(sn, sm, ALL if sn.startswith('C') else models, RES, X, ei, A['ccd'], FOLD, True)
for sn in ('C', 'C_hi'):
    res['sets'][sn.replace('C', 'Ca')] = score_set(sn.replace('C', 'Ca'), SETS[sn], BASE + ['atm_' + k for k in AM], RES, X, ei,
                                                  A['ccd'], FOLD, False)

# ---- T: the thread's own held-out stars, its models alone, all pairs
TT = dict(exp=[], ra=[], dec=[], ccd=[], snr=[]); TR = {'atm_' + k: ([], [], []) for k in AM}
for e in np.unique(P['expnum']):
    ff = glob.glob('/scratch/cmurray/starsel/fit5/fit-%d*.npz' % e)
    if not ff: continue
    z = np.load(ff[0]); sel = np.flatnonzero(P['expnum'] == e); row = P['row'][sel]; s = z['star'][row]
    for k_, c_ in (('ra', 'c_XWIN_WORLD'), ('dec', 'c_YWIN_WORLD'), ('ccd', 'c_ccd'), ('snr', 'c_SNR_WIN')): TT[k_].append(z[c_][row])
    TT['exp'].append(np.full(len(sel), e))
    for k in AM:
        TR['atm_' + k][0].append(s[:, 0] - P[k + '_g1'][sel]); TR['atm_' + k][1].append(s[:, 1] - P[k + '_g2'][sel])
        TR['atm_' + k][2].append((s[:, 2] - P[k + '_T'][sel]) / s[:, 2])
TT = {k: np.concatenate(v) for k, v in TT.items()}; TR = {m: tuple(np.concatenate(x) for x in v) for m, v in TR.items()}
assert set(np.unique(TT['exp'])) <= set(exps.tolist())
tei = np.searchsorted(exps, TT['exp'])
TX = np.c_[np.cos(np.radians(TT['dec'])) * np.cos(np.radians(TT['ra'])), np.cos(np.radians(TT['dec'])) * np.sin(np.radians(TT['ra'])),
           np.sin(np.radians(TT['dec']))]
tgood = np.isfinite(np.vstack([np.vstack(v) for v in TR.values()])).all(0)
print('T: thread held-out stars', len(tei), 'finite', tgood.sum(), flush=True)
for sn, sm in (('T', tgood), ('T_hi', tgood & (TT['snr'] > 120))):
    res['sets'][sn] = score_set(sn, sm, list(TR), TR, TX, tei, TT['ccd'], np.zeros(len(tei), int), False)
json.dump(res, open(OUT, 'w'), indent=1)
print('wrote', OUT)
