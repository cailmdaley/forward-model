"""Why stack.py's +XC and vs_river.py's +XC' disagree: both offset fits on the same stars, scored on the same pairs.

  python offchk.py -> offchk.json (this folder)

Stars: every star of /scratch/cmurray/psf_improved/stack2/exp-*.npz (stack.py's own input set, same order, so stack.py's
star folds are recomputed exactly). C: vs_river.py's scored set (reserve, peak < 2e4, g-i in range, matched within 0.5"
to the atmosphere thread's held-out c_test stars, finite W8 and fit5 star). R: score_scales' reserve set.

Offset fits (exposure offset then per-CCD offset, on the residual q1, q2, T*/T-1 of a base model):
  file       stack.py's own +XC, read from the npz (fold cross-fit: fold f from the other 3 folds, all clean stars)
  stk_fold   stack.py's estimator re-implemented, same folds and fit stars (must equal `file`)
  vsr        vs_river.offsets() copied verbatim, fitted on reserve stars outside C (vs_river's own fit set)
  vsr_allout vs_river's estimator fitted on ALL clean stars outside C (reserve or not)
  stk_resout stack's estimator (noise-model weights, stack's global tau2) fitted on reserve stars outside C
  stk_allout stack's estimator fitted on all clean stars outside C
  L2O        stack's estimator, for each pair (i, j) fitted on all clean stars of the exposure except i and j
             (exact: the sums are linear).  Lets every pair be scored, not only same-fold ones.
  L2O_res    as L2O, fit stars restricted to reserve stars.
Pair sets: *_all (all same-exposure pairs) and *_sf (same-fold pairs only, the only fair set for file/stk_fold).
rho1 = <q_i.q_j> (xi+, q = e_star - e_model), bins 0.4-1, 1-5, 5-10, 10-60 arcmin, plus 'sameCCD' (all same-CCD pairs:
V's pairs, without V's global-mean subtraction) and the 1-5' bin split into same-CCD / cross-CCD pairs. Errors:
night-block bootstrap (score_scales' resamples, maps.pkl nights), 300 draws; differences vs the base are formed inside
each draw (paired). Decomposition of each change: d<qq> = -<c_i q_j + c_j q_i> (removal) + <c_i c_j> (added power).
"""
import glob, json, pickle, numpy as np
from scipy.spatial import cKDTree

ATM = '/project/6001537/cmurray/psf_atmosphere/'
P = np.load(ATM + 'out/gp_preds_for_megacam.npz')
BASES = ['p07Ap', 'r1']
fs = sorted(glob.glob('/scratch/cmurray/psf_improved/stack2/exp-*.npz'))
L = {k: [] for k in ('exp', 'ccd', 'idx', 'X', 'star', 'snr', 'peak', 'gi', 'res', 'inC') + tuple(BASES) + tuple(b + '+XC' for b in BASES)}
for f in fs:
    z = np.load(f); E = int(z['exp'][0]); n = len(z['exp'])
    ra, de = z['XWIN_WORLD'], z['YWIN_WORLD']
    X = np.c_[np.cos(np.radians(de)) * np.cos(np.radians(ra)), np.cos(np.radians(de)) * np.sin(np.radians(ra)), np.sin(np.radians(de))]
    gi = z['gi']; st = z['star'][:, :3].astype(float)
    use = z['r1_reserve'] & (z['peak'] < 2e4) & (~np.isfinite(gi) | ((gi > 0) & (gi < 3.5))) & np.isfinite(st).all(1) & (st[:, 2] > 0)
    inC = np.zeros(n, bool)
    sel = np.flatnonzero(P['expnum'] == E); ff = glob.glob('/scratch/cmurray/starsel/fit5/fit-%d*.npz' % E)
    k = np.flatnonzero(use)
    if len(sel) and ff and len(k):        # vs_river.py lines 44-49, 73, 125
        zf = np.load(ff[0]); row = P['row'][sel]; ra2, de2 = zf['c_XWIN_WORLD'][row], zf['c_YWIN_WORLD'][row]
        cd = np.cos(np.radians(de[k].mean()))
        dd, j = cKDTree(np.c_[ra2 * cd, de2]).query(np.c_[ra[k] * cd, de[k]], distance_upper_bound=0.5 / 3600)
        h = np.isfinite(dd); jj = sel[j[h]]
        fin = np.isfinite(np.c_[[P[m + s][jj] for m in ('PX', 'W8') for s in ('_g1', '_g2', '_T')]].T).all(1)
        fin &= np.isfinite(z['r1'][k[h], :3].astype(float)).all(1)
        ms = zf['star'][row][j[h], :3]; fin &= np.isfinite(ms).all(1) & (ms[:, 2] > 0)
        inC[k[h][fin]] = True
    for key, v in (('exp', np.full(n, E)), ('ccd', z['ccd'].astype(int)), ('idx', np.arange(n)), ('X', X), ('star', st),
                   ('snr', z['SNR_WIN']), ('peak', z['peak']), ('gi', gi), ('res', use), ('inC', inC)):
        L[key].append(v)
    for b in BASES + [b + '+XC' for b in BASES]: L[b].append(z[b][:, :3].astype(float))
A = {k: np.concatenate(v) for k, v in L.items()}
n = len(A['exp']); exps = np.unique(A['exp']); ne = len(exps); ei = np.searchsorted(exps, A['exp'])
FOLD = ((A['exp'] * 1000003 + A['idx'] * 7919) % 2147483647) % 4
ccdkey = ei * 64 + A['ccd']
R = A['res']; C = A['inC']; hi = A['snr'] > 120
print('stars', n, 'exposures', ne, 'R', R.sum(), 'C', C.sum(), flush=True)

def resid(m):
    st = A['star']; return np.c_[st[:, 0] - m[:, 0], st[:, 1] - m[:, 1], st[:, 2] / m[:, 2] - 1]

# ---------------- stack.py's estimator (stack.py lines 61, 75-94, 124-153, 218-224)
good = np.isfinite(A['star']).all(1) & (A['star'][:, 2] > 0) & (A['peak'] < 2e4) & np.isfinite(A['snr']) & (A['snr'] > 0)

def noise_model(r, ok):
    out = []
    for c in range(3):
        s1 = np.bincount(ccdkey[ok], r[ok, c], ne * 64); cnt = np.bincount(ccdkey[ok], minlength=ne * 64)
        mu = s1 / np.maximum(cnt, 1); d2 = (r[ok, c] - mu[ccdkey[ok]]) ** 2 * cnt[ccdkey[ok]] / np.maximum(cnt[ccdkey[ok]] - 1, 1)
        x = 1 / A['snr'][ok] ** 2; ab = np.linalg.lstsq(np.c_[x, np.ones_like(x)], d2, rcond=None)[0]
        out.append(np.maximum(ab, [0, 1e-8]))
    return np.array(out)

def shrink_tau2(r, ok, key, nkey, s2):
    w = ok.astype(float); r = np.where(ok, r, 0.); s2 = np.where(ok, s2, 0.)
    cnt = np.bincount(key, w, nkey); s1 = np.bincount(key, w * r, nkey); sn = np.bincount(key, w * s2, nkey)
    mu = s1 / np.maximum(cnt, 1); nv = sn / np.maximum(cnt, 1) ** 2; has = cnt > 2
    return max(np.average(mu[has] ** 2 - nv[has], weights=cnt[has]), 0)

def stk_fit(r, fitm, s2, tau2):
    """stack.py offsets_on (exposure then CCD, inverse-variance weights, shrink tau2/(tau2+1/sum w)), fitted on fitm,
    evaluated at every star of the exposure. Vectorised over exposures."""
    pred = np.zeros((n, 3))
    for c in range(3):
        w = np.where(fitm, 1 / s2[:, c], 0.); rr = np.where(fitm, r[:, c], 0.)
        We = np.bincount(ei, w, ne); Se = np.bincount(ei, w * rr, ne)
        ex = np.where(We > 0, tau2[c][0] / (tau2[c][0] + 1 / np.maximum(We, 1e-300)) * Se / np.maximum(We, 1e-300), 0.)
        Wk = np.bincount(ccdkey, w, ne * 64); Sk = np.bincount(ccdkey, w * (rr - ex[ei]), ne * 64)
        cc = np.where(Wk > 0, tau2[c][1] / (tau2[c][1] + 1 / np.maximum(Wk, 1e-300)) * Sk / np.maximum(Wk, 1e-300), 0.)
        pred[:, c] = np.where(We[ei] > 0, ex[ei] + cc[ccdkey], 0.)
    return pred

# ---------------- vs_river.offsets(), verbatim apart from the arrays it reads (vs_river.py lines 84-97)
def vsr_fit(r, fit):
    corr = np.zeros_like(r); ok = fit & (abs(r[:, 2]) < 0.2) & (np.hypot(r[:, 0], r[:, 1]) < 0.15); info = []
    for unit in (ei, ei * 64 + A['ccd']):
        rr = r - corr; u = np.unique(unit[ok], return_inverse=True)[1]; nu = u.max() + 1
        cnt = np.bincount(u, minlength=nu).astype(float); mean = np.stack([np.bincount(u, rr[ok, c], nu) for c in range(3)], 1) / cnt[:, None]
        var = np.stack([np.bincount(u, rr[ok, c] ** 2, nu) for c in range(3)], 1) / cnt[:, None] - mean ** 2
        s2 = np.median(var, 0); tau2 = np.maximum(np.var(mean[cnt >= 5], 0) - np.median(s2[None] / cnt[cnt >= 5, None], 0), 0)
        shr = mean * tau2 / (tau2 + s2 / cnt[:, None])
        lut = dict(zip(np.unique(unit[ok]), shr)); add = np.array([lut.get(v, np.zeros(3)) for v in unit])
        corr = corr + add; info.append(dict(s2=s2.tolist(), tau2=tau2.tolist(), median_n=float(np.median(cnt)),
                                            median_lambda=np.median(tau2 / (tau2 + s2 / cnt[:, None]), 0).tolist()))
    return corr, info

# ---------------- bootstrap and pairs
rng = np.random.default_rng(1)
_E = pickle.load(open('/project/6001537/cmurray/psf_report/out/maps.pkl', 'rb'))['exp']
_nm = {int(str(x).rstrip('p')): i for i, x in enumerate(_E['names'])}
_night = np.array([_E['night'][_nm[int(e)]] if int(e) in _nm else -1 - k for k, e in enumerate(exps)])
_un, _ni = np.unique(_night, return_inverse=True); _nn = len(_un)
NB = 300
BOOT = np.array([np.bincount(rng.integers(0, _nn, _nn), minlength=_nn)[_ni] for _ in range(NB)], float)
print('nights', _nn, flush=True)
BINS = np.array([0.4, 1., 5., 10., 60.]); BN = ['0.4-1', '1-5', '5-10', '10-60']
COLS = BN + ['sameCCD', '1-5_sameCCD', '1-5_crossCCD']; nc = len(COLS)

def pairs(mask, samefold):
    I, J, B = [], [], []
    for e in range(ne):
        k = np.flatnonzero(mask & (ei == e))
        if len(k) < 2: continue
        pp = cKDTree(A['X'][k]).query_pairs(2 * np.sin(np.radians(BINS[-1] / 60) / 2), output_type='ndarray')
        if len(pp) == 0: continue
        a, b = k[pp[:, 0]], k[pp[:, 1]]
        d = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(A['X'][a] - A['X'][b], axis=1) / 2, 0, 1))) * 60
        bb = np.searchsorted(BINS, d) - 1; ok = (bb >= 0) & (bb < len(BN))
        if samefold: ok &= FOLD[a] == FOLD[b]
        I.append(a[ok]); J.append(b[ok]); B.append(bb[ok])
    I, J, B = map(np.concatenate, (I, J, B))
    sc = A['ccd'][I] == A['ccd'][J]
    # column membership: (pair index, column)
    cols = [(np.arange(len(I)), B), (np.flatnonzero(sc), np.full(sc.sum(), 4)),
            (np.flatnonzero(sc & (B == 1)), np.full((sc & (B == 1)).sum(), 5)), (np.flatnonzero(~sc & (B == 1)), np.full((~sc & (B == 1)).sum(), 6))]
    pi = np.concatenate([c[0] for c in cols]); pc = np.concatenate([c[1] for c in cols])
    return dict(I=I, J=J, pi=pi, pc=pc, e=ei[I][pi])

def accum(PS, v):
    num = np.zeros((ne, nc)); np.add.at(num, (PS['e'], PS['pc']), v[PS['pi']]); return num

def stat(PS, num_m, num_0, den):
    v = num_m.sum(0) / den.sum(0); vb = (BOOT @ num_m) / (BOOT @ den)
    v0 = num_0.sum(0) / den.sum(0); v0b = (BOOT @ num_0) / (BOOT @ den)
    return dict(rho1=v.tolist(), rho1_sd=vb.std(0).tolist(), diff=(v - v0).tolist(), diff_sd=(vb - v0b).std(0).tolist())

def L2O(PS, r, fitm, s2, tau2):
    """per-pair products with offsets fitted on fitm minus {i, j}; returns products and correction products."""
    I, J = PS['I'], PS['J']; prod = np.zeros(len(I)); remv = np.zeros(len(I)); cc_ = np.zeros(len(I))
    for c in range(2):
        w = np.where(fitm, 1 / s2[:, c], 0.); rr = np.where(fitm, r[:, c], 0.); wr = w * rr
        We = np.bincount(ei, w, ne); Se = np.bincount(ei, wr, ne)
        Wk = np.bincount(ccdkey, w, ne * 64); Sk = np.bincount(ccdkey, wr, ne * 64)
        e = ei[I]; We2 = We[e] - w[I] - w[J]; Se2 = Se[e] - wr[I] - wr[J]
        ex = np.where(We2 > 0, tau2[c][0] / (tau2[c][0] + 1 / np.maximum(We2, 1e-300)) * Se2 / np.maximum(We2, 1e-300), 0.)
        same = ccdkey[I] == ccdkey[J]
        def at(a, b):
            Wa = Wk[ccdkey[a]] - w[a] - np.where(same, w[b], 0.); Sa = Sk[ccdkey[a]] - wr[a] - np.where(same, wr[b], 0.)
            cc = np.where(Wa > 1e-12 * np.maximum(Wk[ccdkey[a]], 1e-300), tau2[c][1] / (tau2[c][1] + 1 / np.maximum(Wa, 1e-300)) * (Sa - ex * Wa) / np.maximum(Wa, 1e-300), 0.)
            return np.where(We2 > 0, ex + cc, 0.)
        ci, cj = at(I, J), at(J, I)
        qi, qj = r[I, c], r[J, c]
        prod += (qi - ci) * (qj - cj); remv += -(ci * qj + cj * qi); cc_ += ci * cj
    return prod, remv, cc_

def pair_terms(PS, r, pred):
    I, J = PS['I'], PS['J']; q, c = r[:, :2], pred[:, :2]
    prod = ((q[I] - c[I]) * (q[J] - c[J])).sum(1); remv = -(c[I] * q[J] + c[J] * q[I]).sum(1); cc = (c[I] * c[J]).sum(1)
    return prod, remv, cc

OUT = dict(n_stars=int(n), n_R=int(R.sum()), n_C=int(C.sum()), cols=COLS, nboot=NB, n_nights=int(_nn), bases={})
for Bn in BASES:
    m = A[Bn]; r = resid(m)
    ok = good & np.isfinite(m).all(1) & (m[:, 2] > 0)
    ok &= (np.abs(r[:, 2]) < 0.2) & (np.abs(r[:, 0]) < 0.15) & (np.abs(r[:, 1]) < 0.15)
    nm_ = noise_model(r, ok); s2 = np.c_[[nm_[c, 0] / A['snr'] ** 2 + nm_[c, 1] for c in range(3)]].T
    tau2 = [[shrink_tau2(r[:, c], ok, ei, ne, s2[:, c]), shrink_tau2(r[:, c], ok, ccdkey, ne * 64, s2[:, c])] for c in range(3)]
    # tau2 of the per-CCD means AFTER the exposure mean is removed (stack.py line 224 measures it on r0, exposure offsets included)
    em = np.stack([np.bincount(ei[ok], r[ok, c], ne) / np.maximum(np.bincount(ei[ok], minlength=ne), 1) for c in range(3)], 1)
    tau2c_within = [shrink_tau2(r[:, c] - em[ei, c], ok, ccdkey, ne * 64, s2[:, c]) for c in range(3)]
    print(Bn, 'stack tau2 [exp, ccd]', np.array(tau2).tolist(), 'ccd tau2 after exposure mean removed', tau2c_within, flush=True)
    finite = np.isfinite(r).all(1)
    pred = {}
    mx = A[Bn + '+XC']; pred['file'] = np.c_[mx[:, 0] - m[:, 0], mx[:, 1] - m[:, 1], mx[:, 2] / m[:, 2] - 1]
    pf = np.zeros((n, 3))
    for f in range(4):
        p = stk_fit(r, ok & (FOLD != f), s2, tau2); pf[FOLD == f] = p[FOLD == f]
    pred['stk_fold'] = pf
    chk = np.nanmax(np.abs(pred['file'][finite] - pf[finite]), 0)
    print(Bn, 'max |file - stk_fold|', chk, flush=True)
    vfit = ~C & R & np.isfinite(resid(A['r1'])).all(1)                 # vs_river.py line 98 (its S holds reserve 'use' stars only)
    pv, info_v = vsr_fit(np.where(finite[:, None], r, np.nan), vfit); pred['vsr'] = pv
    pv2, info_v2 = vsr_fit(np.where(finite[:, None], r, np.nan), ok & ~C); pred['vsr_allout'] = pv2
    pred['stk_resout'] = stk_fit(r, ok & ~C & R, s2, tau2)
    pred['stk_allout'] = stk_fit(r, ok & ~C, s2, tau2)
    # fit-star counts per scored CCD-exposure
    cnts = {}
    for nm, fm in (('stack_fold_fit', ok & (FOLD != 0)), ('vsr_fit', vfit & (abs(r[:, 2]) < 0.2) & (np.hypot(r[:, 0], r[:, 1]) < 0.15)), ('allout_fit', ok & ~C)):
        cn = np.bincount(ccdkey[fm], minlength=ne * 64); cnts[nm] = dict(median_per_CCD_at_C_stars=float(np.median(cn[ccdkey[C]])), per_exposure=float(fm.sum() / ne))
    # calibration of each prediction against C's own residual: per-star regression of q on prediction (pooled over g1, g2)
    calib = {}
    for k, p in pred.items():
        s = C & finite & np.isfinite(p).all(1); x = p[s, :2].ravel(); y = r[s, :2].ravel()
        calib[k] = dict(slope=float((x * y).sum() / (x * x).sum()), corr=float(np.corrcoef(x, y)[0, 1]), rms_pred=float(np.sqrt((x ** 2).mean())))
        # per-CCD-exposure means of C (vs_river's 'slope'): mean of C residual vs mean prediction
        kk = ccdkey[s]; cn = np.bincount(kk, minlength=ne * 64); h = cn[kk] >= 3
        my = np.stack([np.bincount(kk, r[s, c], ne * 64) / np.maximum(cn, 1) for c in range(2)], 1)
        mp = np.stack([np.bincount(kk, p[s, c], ne * 64) / np.maximum(cn, 1) for c in range(2)], 1)
        u = np.flatnonzero(cn >= 3); X_, Y_ = mp[u].ravel(), my[u].ravel()
        calib[k].update(ccd_slope=float((X_ * Y_).sum() / (X_ * X_).sum()), ccd_corr=float(np.corrcoef(X_, Y_)[0, 1]), n_ccd=int(len(u)))
    print(Bn, 'calibration on C', json.dumps(calib), flush=True)
    res = dict(tau2_stack=tau2, tau2_ccd_after_exposure_mean=tau2c_within, vsr_info=info_v, vsr_allout_info=info_v2,
               max_abs_file_minus_reimpl=chk.tolist(), fit_counts=cnts, calibration_on_C=calib, sets={})
    SETS = [('C_all', C, False, ['vsr', 'vsr_allout', 'stk_resout', 'stk_allout', 'L2O', 'L2O_res']),
            ('C_hi_all', C & hi, False, ['vsr', 'stk_allout', 'L2O']),
            ('C_sf', C, True, ['file', 'stk_fold', 'vsr', 'vsr_allout', 'stk_resout', 'stk_allout', 'L2O']),
            ('R_sf', R, True, ['file', 'L2O', 'L2O_res']),
            ('R_all', R, False, ['L2O', 'L2O_res']),
            ('R_hi_sf', R & hi, True, ['file', 'L2O']),
            ('R_hi_all', R & hi, False, ['L2O'])]
    for sn, sm, sf, meths in SETS:
        sm = sm & finite & np.isfinite(m).all(1)
        PS = pairs(sm, sf)
        den = accum(PS, np.ones(len(PS['I'])))
        q = r[:, :2]; p0 = (q[PS['I']] * q[PS['J']]).sum(1); num0 = accum(PS, p0)
        o = dict(n=int(sm.sum()), n_pairs=den.sum(0).astype(int).tolist(), base=stat(PS, num0, num0, den), models={})
        for mt in meths:
            if mt == 'L2O': prod, remv, cc = L2O(PS, r, ok, s2, tau2)
            elif mt == 'L2O_res': prod, remv, cc = L2O(PS, r, ok & R, s2, tau2)
            else: prod, remv, cc = pair_terms(PS, r, pred[mt])
            numm = accum(PS, prod); d = stat(PS, numm, num0, den)
            d['removal'] = (accum(PS, remv).sum(0) / den.sum(0)).tolist(); d['added_power'] = (accum(PS, cc).sum(0) / den.sum(0)).tolist()
            o['models'][mt] = d
            print('%-4s %-9s %-11s' % (Bn, sn, mt) + ' '.join('%s %+.3f+-%.3f' % (cn, 1e7 * a, 1e7 * b) for cn, a, b in zip(COLS, d['diff'], d['diff_sd'])), flush=True)
        print('%-4s %-9s base rho1 1e-7 ' % (Bn, sn) + ' '.join('%.2f+-%.2f' % (1e7 * a, 1e7 * b) for a, b in zip(o['base']['rho1'], o['base']['rho1_sd'])), 'pairs', o['n_pairs'], flush=True)
        res['sets'][sn] = o
    OUT['bases'][Bn] = res
json.dump(OUT, open('/project/6001537/cmurray/psf_improved/offsets_check/offchk.json', 'w'), indent=1)
print('wrote offchk.json')
