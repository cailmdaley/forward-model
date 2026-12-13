"""SUPERSEDED IN PART (12 Dec): the premise below is wrong. Both threads use the same sky-frame HSM on the same vignettes
(stars agree to 1e-9); this thread's PX is box_pha, a held-out 0.7-px refit, not released PSFEx. The direct residuals
(r1, p07Ap, mine:PX, mine:W8, mine:NB8) are valid; every Jacobian-mapped quantity (r1W8, r1NB8, mine:PXp07, mine:W8p07)
and the offsets() shrinkage (median s2, under-shrinks) are not.

gp8 against the build thread's PSFEx-0.7 + offsets, on the same stars, in one star measurement.

The build thread (psf_improved/, stack2/exp-*.npz) measures stars and models with HSM in sky coordinates on its own
stamps; this thread uses pixel-frame HSM on the fit5 stamps. The same released PSFEx scores differently in the two, so
models are compared here in the build thread's measurement:
  r1         released PSFEx (its r1)
  r1+W8      r1 plus gp8's correction: W8 - PX from out/gp_preds_for_megacam.npz, mapped from the pixel frame to sky by
             each star's Jacobian (moment matrices), size as a ratio. Likewise r1+NB8.
  p07Ap      PSFEx refitted at 0.7 px on Gaia-seeded sample A, peak < 2e4
  p07Ap+XC'  p07Ap plus a per-exposure and a per-CCD offset (shrunk as stack.py does), fitted ONLY on reserve stars
             outside the scored set, so no scored star's partner enters its correction and all pairs are fair.
  r1+W8+XC'  the same offsets fitted on r1+W8's residual (outside stars carry no W8 prediction, so the offsets are fitted
             on r1's residual minus the mean W8 correction of the scored stars of that CCD: see note in the code).
Scored set C: the build thread's run-1 reserve stars (peak < 2e4, g-i in range) that are also in this thread's held-out
fifth (matched within 0.5"). Neither base PSFEx nor gp8 trained on them. rho1 = xi+ of e_star - e_model over all
same-exposure pairs, by separation; errors from a night-block bootstrap, paired across models.
  python vs_river.py -> out/vs_river.json
"""
import glob, json, numpy as np
from scipy.spatial import cKDTree

P = np.load('out/gp_preds_for_megacam.npz')
M = np.load('out/expmeta.npz'); NIGHT = dict(zip(M['names'].astype(np.int64), M['night']))
BINS = np.array([0.4, 1., 5., 10., 60.]); BN = ['0.4-1', '1-5', '5-10', '10-60']; nb = len(BN)

def g2M(g1, g2, T):   # HSM shear and T -> moment matrix (e = 2g/(1+g^2))
    gg = g1**2 + g2**2; e1, e2 = 2*g1/(1 + gg), 2*g2/(1 + gg)
    return 0.5*T[:, None, None]*np.stack([np.stack([1 + e1, e2], -1), np.stack([e2, 1 - e1], -1)], -2)
def M2g(Mm):
    T = Mm[:, 0, 0] + Mm[:, 1, 1]; e1 = (Mm[:, 0, 0] - Mm[:, 1, 1])/T; e2 = 2*Mm[:, 0, 1]/T
    ee = np.sqrt(e1**2 + e2**2); f = 1/(1 + np.sqrt(np.maximum(1 - ee**2, 0)))
    return e1*f, e2*f, T

S = {k: [] for k in ('exp', 'ccd', 'X', 'inC', 'star', 'r1', 'p07Ap', 'r1W8', 'r1NB8', 'snr', 'chk', 'm_star', 'm_PX', 'm_W8', 'm_NB8', 'm_PXp07', 'm_W8p07')}
for f in sorted(glob.glob('/scratch/cmurray/psf_improved/stack2/exp-*.npz')):
    z = np.load(f); E = int(z['exp'][0])
    gi = z['gi']; use = z['r1_reserve'] & (z['peak'] < 2e4) & (~np.isfinite(gi) | ((gi > 0) & (gi < 3.5)))
    st = z['star'][:, :3].astype(float); use &= np.isfinite(st).all(1) & (st[:, 2] > 0)
    k = np.flatnonzero(use); n = len(k)
    ra, de = z['XWIN_WORLD'][k], z['YWIN_WORLD'][k]
    X = np.c_[np.cos(np.radians(de))*np.cos(np.radians(ra)), np.cos(np.radians(de))*np.sin(np.radians(ra)), np.sin(np.radians(de))]
    inC = np.zeros(n, bool); W8 = np.full((n, 3), np.nan); NB8 = np.full((n, 3), np.nan); chk = np.full((n, 3), np.nan)
    MINE = {q: np.full((n, 3), np.nan) for q in ('m_star', 'm_PX', 'm_W8', 'm_NB8', 'm_PXp07', 'm_W8p07')}
    sel = np.flatnonzero(P['expnum'] == E); ff = glob.glob('/scratch/cmurray/starsel/fit5/fit-%d*.npz' % E)
    if len(sel) and ff:
        zf = np.load(ff[0]); row = P['row'][sel]; ra2, de2 = zf['c_XWIN_WORLD'][row], zf['c_YWIN_WORLD'][row]
        cd = np.cos(np.radians(de.mean()))
        dd, j = cKDTree(np.c_[ra2*cd, de2]).query(np.c_[ra*cd, de], distance_upper_bound=0.5/3600)
        h = np.isfinite(dd); inC[h] = True; jj = sel[j[h]]
        jac = z['jac'][k][h].astype(float).reshape(-1, 2, 2)          # sky arcsec per pixel: [[du/dx, du/dy], [dv/dx, dv/dy]]
        sky = {}
        for m in ('PX', 'W8', 'NB8'):
            Mm = g2M(P[m + '_g1'][jj], P[m + '_g2'][jj], P[m + '_T'][jj])
            sky[m] = M2g(np.einsum('nij,njk,nlk->nil', jac, Mm, jac))
        r1 = z['r1'][k][h, :3].astype(float)
        chk[h] = np.c_[r1[:, 0] - sky['PX'][0], r1[:, 1] - sky['PX'][1], r1[:, 2]/sky['PX'][2] - 1]
        # the reverse map, into this thread's measurement: p07Ap's change from r1, sky -> pixel by the inverse Jacobian
        Ji = np.linalg.inv(jac); pix = {}
        for m in ('r1', 'p07Ap'):
            q = z[m][k][h, :3].astype(float); pix[m] = M2g(np.einsum('nij,njk,nlk->nil', Ji, g2M(q[:, 0], q[:, 1], q[:, 2]), Ji))
        MINE['m_star'][h] = zf['star'][row][j[h], :3]
        for m in ('PX', 'W8', 'NB8'):
            MINE['m_' + m][h] = np.c_[P[m + '_g1'][jj], P[m + '_g2'][jj], P[m + '_T'][jj]]
        for m in ('PX', 'W8'):
            b = MINE['m_' + m][h]
            MINE['m_%sp07' % m][h] = np.c_[b[:, 0] + pix['p07Ap'][0] - pix['r1'][0], b[:, 1] + pix['p07Ap'][1] - pix['r1'][1], b[:, 2]*pix['p07Ap'][2]/pix['r1'][2]]
        for m, out in (('W8', W8), ('NB8', NB8)):
            out[h] = np.c_[r1[:, 0] + sky[m][0] - sky['PX'][0], r1[:, 1] + sky[m][1] - sky['PX'][1], r1[:, 2]*sky[m][2]/sky['PX'][2]]
    for key, v in (('exp', np.full(n, E)), ('ccd', z['ccd'][k]), ('X', X), ('inC', inC), ('star', st[k]), ('r1', z['r1'][k, :3]),
                   ('p07Ap', z['p07Ap'][k, :3]), ('r1W8', W8), ('r1NB8', NB8), ('snr', z['SNR_WIN'][k]), ('chk', chk)) + tuple(MINE.items()):
        S[key].append(v)
S = {k: np.concatenate(v) for k, v in S.items()}
C = S['inC'] & np.isfinite(S['r1W8']).all(1)
exps = np.unique(S['exp']); ei = np.searchsorted(exps, S['exp']); ne = len(exps)
c = S['chk'][C]
print('stars: reserve %d, scored C %d, exposures %d' % (len(C), C.sum(), len(np.unique(S['exp'][C]))))
print('frame check, r1 - J(PX) on C: median %s, robust sd %s' % (np.round(np.median(c, 0), 5), np.round(1.4826*np.median(abs(c - np.median(c, 0)), 0), 5)))

def resid(m): st = S['star']; Mm = S[m].astype(float); return np.c_[st[:, 0] - Mm[:, 0], st[:, 1] - Mm[:, 1], st[:, 2]/Mm[:, 2] - 1]
RES = {m: resid(m) for m in ('r1', 'p07Ap', 'r1W8', 'r1NB8')}
for m in ('PX', 'W8', 'NB8', 'PXp07', 'W8p07'):   # this thread's measurement: pixel-frame HSM on the fit5 stamps
    st, Mm = S['m_star'], S['m_' + m]; RES['mine:' + m] = np.c_[st[:, 0] - Mm[:, 0], st[:, 1] - Mm[:, 1], st[:, 2]/Mm[:, 2] - 1]

def offsets(r, fit, score):
    """per-exposure then per-CCD offsets of residual r, fitted on `fit` stars, applied at `score` stars; shrunk by
    tau^2/(tau^2 + s^2/n) with tau^2 the between-unit variance (as stack.py)."""
    corr = np.zeros_like(r); ok = fit & (abs(r[:, 2]) < 0.2) & (np.hypot(r[:, 0], r[:, 1]) < 0.15)
    for unit in (ei, ei*64 + S['ccd']):
        rr = r - corr; u = np.unique(unit[ok], return_inverse=True)[1]; nu = u.max() + 1
        cnt = np.bincount(u, minlength=nu).astype(float); mean = np.stack([np.bincount(u, rr[ok, c], nu) for c in range(3)], 1)/cnt[:, None]
        var = np.stack([np.bincount(u, rr[ok, c]**2, nu) for c in range(3)], 1)/cnt[:, None] - mean**2
        s2 = np.median(var, 0); tau2 = np.maximum(np.var(mean[cnt >= 5], 0) - np.median(s2[None]/cnt[cnt >= 5, None], 0), 0)
        shr = mean*tau2/(tau2 + s2/cnt[:, None])
        lut = dict(zip(np.unique(unit[ok]), shr)); add = np.array([lut.get(v, np.zeros(3)) for v in unit])
        corr = corr + add
    out = r - corr; out[~score] = np.nan
    return out
fit = ~S['inC'] & np.isfinite(RES['r1']).all(1)
RES['p07Ap+XC'] = offsets(RES['p07Ap'], fit, C)
RES['r1+XC'] = offsets(RES['r1'], fit, C)
# W8 is only known at C stars, so the outside stars' residual is r1's; the offsets fitted there are r1's offsets. Applying
# them to r1+W8 double-counts whatever offset W8 already removed, so r1+W8+XC is r1+XC's correction applied on top of W8's
# within-CCD shape only: W8 - (its own CCD mean over the scored stars) + r1's offsets.
w = RES['r1W8'] - RES['r1']                     # minus W8's correction, at C stars
key = ei*64 + S['ccd']; ucm = np.zeros_like(w)
for kk in np.unique(key[C]):
    s = C & (key == kk); ucm[s] = w[s].mean(0)
RES['r1+W8+XC'] = RES['r1+XC'] + (w - ucm)

nights = np.array([NIGHT.get(e, -1 - i) for i, e in enumerate(exps)]); un, ni = np.unique(nights, return_inverse=True)
rng = np.random.default_rng(1); BOOT = np.array([np.bincount(rng.integers(0, len(un), len(un)), minlength=len(un))[ni] for _ in range(300)], float)
I, J, B = [], [], []
for e in range(ne):
    k = np.flatnonzero(C & (ei == e))
    if len(k) < 2: continue
    pp = cKDTree(S['X'][k]).query_pairs(2*np.sin(np.radians(BINS[-1]/60)/2), output_type='ndarray')
    a, b = k[pp[:, 0]], k[pp[:, 1]]; d = np.degrees(2*np.arcsin(np.linalg.norm(S['X'][a] - S['X'][b], axis=1)/2))*60
    bb = np.searchsorted(BINS, d) - 1; ok = (bb >= 0) & (bb < nb); I.append(a[ok]); J.append(b[ok]); B.append(bb[ok])
I, J, B = map(np.concatenate, (I, J, B))
def score(r, sub):
    o = sub[I] & sub[J]; v = (r[I, 0]*r[J, 0] + r[I, 1]*r[J, 1])[o]
    num = np.zeros((ne, nb)); den = np.zeros((ne, nb)); np.add.at(num, (ei[I][o], B[o]), v); np.add.at(den, (ei[I][o], B[o]), 1.)
    t = np.zeros(ne); tn = np.zeros(ne); np.add.at(t, ei[sub], r[sub, 2]**2); np.add.at(tn, ei[sub], 1.)
    return num.sum(0)/den.sum(0), (BOOT @ num)/(BOOT @ den), t.sum()/tn.sum(), (BOOT @ t)/(BOOT @ tn)
C &= np.isfinite(S['m_star']).all(1) & (S['m_star'][:, 2] > 0)
order = ['r1', 'r1+XC', 'p07Ap', 'p07Ap+XC', 'r1W8', 'r1NB8', 'r1+W8+XC', 'mine:PX', 'mine:PXp07', 'mine:W8', 'mine:NB8', 'mine:W8p07']
res = {}
for sn, sub in (('C', C), ('C_hi', C & (S['snr'] > 120))):
    sc = {m: score(RES[m], sub) for m in order}; res[sn] = {}
    print('\n== %s: %d stars, rho1 x1e-6 (all pairs, night bootstrap); dT2 = mean (dT/T)^2 x1e-4; diffs vs p07Ap' % (sn, sub.sum()))
    print('%-12s' % 'model' + ''.join('%22s' % b for b in BN) + '%14s' % 'dT2')
    ref = sc['p07Ap']
    for m in order:
        v, bt, tv, tb = sc[m]
        print('%-12s' % m + ''.join('%11.3f ±%4.2f %+5.1fσ' % (1e6*v[i], 1e6*bt[:, i].std(), (v[i] - ref[0][i])/max((bt[:, i] - ref[1][:, i]).std(), 1e-30)) for i in range(nb))
              + '%9.3f %+5.1fσ' % (1e4*tv, (tv - ref[2])/max((tb - ref[3]).std(), 1e-30)))
        res[sn][m] = dict(rho1=v.tolist(), rho1_sd=bt.std(0).tolist(), d_vs_p07Ap_sd=(bt - ref[1]).std(0).tolist(), dT2=float(tv))
json.dump(dict(bins=BN, n_C=int(C.sum()), sets=res), open('out/vs_river.json', 'w'), indent=1)
