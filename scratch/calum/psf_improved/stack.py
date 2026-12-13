"""The star stage's waterfall: moment-space corrections stacked on each base PSF model, every one cross-fitted, so the
held-out (scored) stars that judge a variant never entered its fit.

  python stack.py 'IN_GLOB' OUTDIR        (IN: stars/exp-<E>.npz from score_exp.py; OUT: one npz per exposure with
                                           the corrected models added, ready for score.py)

Residuals of a base model at a star: r = (g1_star - g1_mod, g2_star - g2_mod, T_star/T_mod - 1). A correction
predicts r; the corrected model is g' = g_mod + pred_g, T' = T_mod (1 + pred_t). Fourth moments are left unchanged.

Steps (letters; a variant is BASE+letters, applied in this order on the residual left by the previous ones):
  S  static chip template: mean residual in NXB x NYB cells of every CCD (W-shape along the long axis), the exposure
     mean removed first. Fitted on OTHER exposures (5 exposure folds), shrunk cell by cell toward 0.
  X  per-exposure offset, from the OTHER star folds of the same exposure (4 folds), shrunk toward 0 by
     tau^2 / (tau^2 + sigma^2/n), tau^2 the between-exposure variance measured on all.
  C  per-CCD offset within the exposure, after X, same cross-fit and shrinkage.
  G  Gaussian process (squared exponential in focal-plane arcmin, noise from S/N) on what is left, within the exposure,
     trained on the other folds' stars of that exposure.
  N  as G, but the training set pools the stars of the night's other exposures, their covariance scaled by
     RHO^|steps apart in the night's sequence| (the 79% adjacent persistence measured by the report thread).
     Other exposures' stars are other observations, never the scored star's own measurement.
Corrections are fitted only on stars whose base residual is modest (|dT/T| < 0.2, |q| < 0.15; blends and
mismatches otherwise dominate the means); every star is still scored. Hyperparameters (length, amplitude per component) are set once, globally, from the base model's residual pairs.

Folds: star fold = hash of (exposure, index) mod 4; exposure fold = hash(exposure) mod 5. Deterministic.
"""
import sys, os, glob, json, pickle
import numpy as np
from scipy.spatial import cKDTree
from scipy.linalg import cho_factor, cho_solve

IN, OUTD = sys.argv[1], sys.argv[2]
os.makedirs(OUTD, exist_ok=True)
BASES = ['r1_cen', 'r1', 'p07Ap']
VARIANTS = ['S', 'X', 'XC', 'SXC', 'G', 'SXCG', 'SXCN']
NXB, NYB = 2, 12                # chip cells: x (2048 px) by y (4612 px, the long axis)
NFS, NFE = 4, 5
RHO = 0.79
PIX_ARCMIN = 0.187 / 60

fs = sorted(glob.glob(IN))
D = [dict(np.load(f)) for f in fs]
ne = len(D); exps = np.array([int(d['exp'][0]) for d in D])
A = {k: np.concatenate([d[k] for d in D]) for k in ['exp', 'ccd', 'XWIN_IMAGE', 'YWIN_IMAGE', 'xfp', 'yfp', 'XWIN_WORLD', 'YWIN_WORLD', 'SNR_WIN', 'peak', 'star'] + BASES}
n = len(A['exp']); ei = np.searchsorted(exps, A['exp'])
idx_in_exp = np.concatenate([np.arange(len(d['exp'])) for d in D])
rng_hash = lambda a, b: (a * 1000003 + b * 7919) % 2147483647
sfold = rng_hash(A['exp'], idx_in_exp) % NFS
efold_e = rng_hash(exps, 17) % NFE; efold = efold_e[ei]
print(ne, 'exposures', n, 'stars', flush=True)

# night membership and order (report thread's exposure table: names, mjd, night)
E = pickle.load(open('/project/6001537/cmurray/psf_report/out/maps.pkl', 'rb'))['exp']
nm = {int(str(x).rstrip('p')): i for i, x in enumerate(E['names'])}
night = np.array([E['night'][nm[e]] if e in nm else -1 - k for k, e in enumerate(exps)])
mjd = np.array([E['mjd'][nm[e]] if e in nm else np.nan for e in exps])
seq = np.zeros(ne, int)
for nt in np.unique(night):
    k = np.flatnonzero(night == nt); seq[k[np.argsort(mjd[k])]] = np.arange(len(k))
print('nights', len(np.unique(night)), 'exposures sharing a night', int(sum(np.sum(night == x) for x in night if np.sum(night == x) > 1)), flush=True)

good = np.isfinite(A['star'][:, :3]).all(1) & (A['star'][:, 2] > 0) & (A['peak'] < 2e4) & np.isfinite(A['SNR_WIN']) & (A['SNR_WIN'] > 0)
xa, ya = A['xfp'] * PIX_ARCMIN, A['yfp'] * PIX_ARCMIN
cellid = (A['ccd'] * NXB + np.clip((A['XWIN_IMAGE'] - 1) // (2048 / NXB), 0, NXB - 1)).astype(int) * NYB + \
         np.clip((A['YWIN_IMAGE'] - 1) // (4612 / NYB), 0, NYB - 1).astype(int)
NCELL = 64 * NXB * NYB
ccdkey = ei * 64 + A['ccd'].astype(int)


def resid(m):
    r = np.full((n, 3), np.nan)
    r[:, 0] = A['star'][:, 0] - m[:, 0]; r[:, 1] = A['star'][:, 1] - m[:, 1]; r[:, 2] = A['star'][:, 2] / m[:, 2] - 1
    return r


def noise_model(r, ok):
    """sigma^2(S/N) = a/SNR^2 + b per component, from the residual's scatter about its per-CCD-exposure mean."""
    out = []
    for c in range(3):
        s1 = np.bincount(ccdkey[ok], r[ok, c], ne * 64); cnt = np.bincount(ccdkey[ok], minlength=ne * 64)
        mu = s1 / np.maximum(cnt, 1); d2 = (r[ok, c] - mu[ccdkey[ok]]) ** 2 * cnt[ccdkey[ok]] / np.maximum(cnt[ccdkey[ok]] - 1, 1)
        x = 1 / A['SNR_WIN'][ok] ** 2
        X = np.c_[x, np.ones_like(x)]; ab = np.linalg.lstsq(X, d2, rcond=None)[0]
        out.append(np.maximum(ab, [0, 1e-8]))
    return np.array(out)


def shrink_mean(r, ok, key, nkey, s2):
    """Per-key mean of r with its shrinkage factor tau^2/(tau^2 + <s2>/n); tau^2 measured across keys (all stars)."""
    w = ok.astype(float); r = np.where(ok, r, 0.); s2 = np.where(ok, s2, 0.)     # 0 * NaN is NaN: failed models must not reach the sums
    cnt = np.bincount(key, w, nkey); s1 = np.bincount(key, w * r, nkey); sn = np.bincount(key, w * s2, nkey)
    mu = s1 / np.maximum(cnt, 1); nv = sn / np.maximum(cnt, 1) ** 2
    has = cnt > 2
    tau2 = max(np.average(mu[has] ** 2 - nv[has], weights=cnt[has]), 0) if has.any() else 0.
    return mu, tau2, nv


def fit_offsets(r, ok, key, nkey, s2, fold, nf):
    """Cross-fitted shrunk per-key offsets: a star in fold f gets the mean of its key over the other folds."""
    pred = np.zeros(n)
    _, tau2, _ = shrink_mean(r, ok, key, nkey, s2)         # hyper-parameter only, global
    for f in range(nf):
        tr = ok & (fold != f)
        mu, _, nv = shrink_mean(r, tr, key, nkey, s2)
        lam = tau2 / (tau2 + nv + 1e-30)
        sel = fold == f; pred[sel] = (lam * mu)[key[sel]]
    return pred


def static(r, ok, s2):
    """S: chip-cell template from other exposures, after removing each exposure's mean."""
    out = np.zeros((n, 3))
    for c in range(3):
        em = np.bincount(ei[ok], r[ok, c], ne) / np.maximum(np.bincount(ei[ok], minlength=ne), 1)
        rr = r[:, c] - em[ei]
        out[:, c] = fit_offsets(rr, ok, cellid, NCELL, s2[:, c], efold, NFE)
    return out


def sqexp(a, b, ell):
    d2 = (a[:, None, 0] - b[None, :, 0]) ** 2 + (a[:, None, 1] - b[None, :, 1]) ** 2
    return np.exp(-0.5 * d2 / ell ** 2)


def offsets_on(r, tr, te, tau2):
    """Shrunk exposure offset, then per-CCD offset, fitted on stars tr alone (one exposure), evaluated at tr and te."""
    s2c = S2C['v']
    def shrunk(key, x, k2):
        out = {}
        for kk in np.unique(key):
            w = key == kk; iv = 1 / s2c[tr][w]; nv = 1 / iv.sum()
            out[kk] = tau2[k2] / (tau2[k2] + nv) * np.average(x[w], weights=iv)
        return out
    ex = shrunk(np.zeros(len(tr), int), r[tr], 0)[0]
    cc = shrunk(A['ccd'][tr], r[tr] - ex, 1)
    at = lambda idx: ex + np.array([cc.get(c, 0.) for c in A['ccd'][idx]])
    return at(tr), at(te)


def xc(r, ok, s2, tau2):
    """X and XC, nested cross-fit: a star in fold f gets offsets fitted on the other folds of its exposure only."""
    pX = np.zeros((n, 3)); pXC = np.zeros((n, 3))
    for e in range(ne):
        mine = np.flatnonzero(ei == e)
        for f in range(NFS):
            te = mine[sfold[mine] == f]; tr = mine[(sfold[mine] != f) & ok[mine]]
            if len(te) == 0 or len(tr) == 0: continue
            for c in range(3):
                S2C['v'] = s2[:, c]
                w = 1 / s2[tr, c]
                lam = tau2[c][0] / (tau2[c][0] + 1 / w.sum())
                pX[te, c] = lam * np.average(r[tr, c], weights=w)
                pXC[te, c] = offsets_on(r[:, c], tr, te, tau2[c])[1]
    return pX, pXC


def gp(r, ok, s2, hyp, pool, tau2=None):
    """G / N: GP posterior mean at each star from the other folds of its exposure (and, if pool, the night's others).
    With tau2, the exposure and per-CCD offsets are first fitted on the same training stars (nested; XC+G)."""
    out = np.zeros((n, 3)); P = np.c_[xa, ya]
    for e in range(ne):
        mine = np.flatnonzero(ei == e)
        sib = np.flatnonzero((night == night[e]) & (np.arange(ne) != e) & (np.abs(seq - seq[e]) <= 3)) if pool else np.array([], int)
        others = np.flatnonzero(np.isin(ei, sib) & ok)
        for f in range(NFS):
            te = mine[sfold[mine] == f]; own = mine[(sfold[mine] != f) & ok[mine]]
            if len(te) == 0 or len(own) < 5: continue
            oth = others
            if len(oth):   # the same physical star seen again in a sibling (dither overlap, ~0.5%) is not training data for itself
                cd = np.cos(np.radians(A['YWIN_WORLD'][te].mean()))
                dd, _ = cKDTree(np.c_[A['XWIN_WORLD'][te] * cd, A['YWIN_WORLD'][te]]).query(
                    np.c_[A['XWIN_WORLD'][oth] * cd, A['YWIN_WORLD'][oth]], distance_upper_bound=1 / 3600)
                oth = oth[~np.isfinite(dd)]
            tr = np.concatenate([own, oth])
            cs = RHO ** np.abs(seq[ei[tr]] - seq[e])                    # 1 for this exposure's own stars
            Cx = RHO ** np.abs(seq[ei[tr]][:, None] - seq[ei[tr]][None, :])
            K0 = sqexp(P[tr], P[tr], hyp['ell']) * Cx
            Ks = sqexp(P[te], P[tr], hyp['ell']) * cs[None, :]
            for c in range(3):
                y = r[tr, c].copy(); base = 0.
                if tau2 is not None:
                    S2C['v'] = s2[:, c]
                    otr, base = offsets_on(r[:, c], own, te, tau2[c]); y[:len(own)] -= otr
                    for e2 in sib:                                     # other exposures: their own offsets, from all their stars
                        k2 = np.flatnonzero(ei[oth] == e2); kall = others[ei[others] == e2]
                        if len(k2): y[len(own) + k2] -= offsets_on(r[:, c], kall, oth[k2], tau2[c])[1]
                K = hyp['amp'][c] * K0 + np.diag(s2[tr, c])
                cf = cho_factor(K, lower=True, check_finite=False)
                out[te, c] = base + hyp['amp'][c] * Ks @ cho_solve(cf, y, check_finite=False)
    return out


def gp_hyper(r, ok, s2):
    """Amplitude per component and one length: from same-exposure pair covariances of the residual (base, after X),
    fitted to amp exp(-d^2/2 ell^2) over 0.5-20 arcmin."""
    edges = np.array([0.5, 1, 2, 3, 5, 8, 12, 20]); num = np.zeros((3, len(edges) - 1)); den = np.zeros(len(edges) - 1)
    for e in range(ne):
        k = np.flatnonzero((ei == e) & ok)
        if len(k) < 2: continue
        t = cKDTree(np.c_[xa[k], ya[k]]); Pp = t.query_pairs(edges[-1], output_type='ndarray')
        if len(Pp) == 0: continue
        d = np.hypot(xa[k[Pp[:, 0]]] - xa[k[Pp[:, 1]]], ya[k[Pp[:, 0]]] - ya[k[Pp[:, 1]]]); b = np.searchsorted(edges, d) - 1
        v = (b >= 0) & (b < len(edges) - 1); den += np.bincount(b[v], minlength=len(den))
        for c in range(3):
            num[c] += np.bincount(b[v], (r[k[Pp[v, 0]], c] * r[k[Pp[v, 1]], c]), len(den))
    cov = num / np.maximum(den, 1); mid = 0.5 * (edges[1:] + edges[:-1])
    best = None
    for ell in (1., 1.5, 2., 3., 4., 6., 8.):
        k = np.exp(-0.5 * mid ** 2 / ell ** 2); amp = np.maximum((cov * k).sum(1) / (k * k).sum(), 1e-12)
        chi = ((cov - amp[:, None] * k) ** 2 / np.maximum(cov.std(1, keepdims=True), 1e-12) ** 2).sum()
        if best is None or chi < best[0]: best = (chi, ell, amp)
    return dict(ell=best[1], amp=best[2], cov=cov.tolist(), mid=mid.tolist())


S2C = {}
log = {}
newmods = {}
for B in BASES:
    m = A[B].astype(float); ok = good & np.isfinite(m[:, :3]).all(1) & (m[:, 2] > 0)
    r0 = resid(m)
    ok &= (np.abs(r0[:, 2]) < 0.2) & (np.abs(r0[:, 0]) < 0.15) & (np.abs(r0[:, 1]) < 0.15)   # fit on clean stars only
    nm_ = noise_model(r0, ok); s2 = np.c_[[nm_[c, 0] / A['SNR_WIN'] ** 2 + nm_[c, 1] for c in range(3)]].T
    pS = static(r0, ok, s2)
    rS = r0 - pS
    tau2 = [[shrink_mean(r0[:, c], ok, ei, ne, s2[:, c])[1], shrink_mean(r0[:, c], ok, ccdkey, ne * 64, s2[:, c])[1]] for c in range(3)]
    pX, pXC = xc(r0, ok, s2, tau2)
    pSX, pSXC = xc(rS, ok, s2, tau2)
    hyp = gp_hyper(r0 - pX, ok, s2)
    print(B, 'noise a,b', nm_.round(6).tolist(), 'tau2', np.array(tau2).round(8).tolist(), 'GP ell %.1f amp' % hyp['ell'], hyp['amp'], flush=True)
    pG = gp(r0, ok, s2, hyp, False)
    # the GP stacked on S and XC sees what they leave: set its length and amplitude on that residual, not on r0 - X
    # (first run: hyperparameters from r0 - X made SXCG worse than XC alone, V/V0 1.13-1.34 on bright stars)
    hypC = gp_hyper(rS - pSXC, ok, s2)
    print(B, 'GP after SXC: ell %.1f amp' % hypC['ell'], hypC['amp'], flush=True)
    pSXCG = gp(rS, ok, s2, hypC, False, tau2)
    pSXCN = gp(rS, ok, s2, hypC, True, tau2)
    P = {'S': pS, 'X': pX, 'XC': pXC, 'SXC': pS + pSXC, 'G': pG, 'SXCG': pS + pSXCG, 'SXCN': pS + pSXCN}
    for v in VARIANTS:
        mm = m.copy(); mm[:, 0] += P[v][:, 0]; mm[:, 1] += P[v][:, 1]; mm[:, 2] *= 1 + P[v][:, 2]
        mm[~(np.isfinite(m[:, :3]).all(1))] = np.nan
        newmods[f'{B}+{v}'] = mm.astype(np.float32)
    log[B] = dict(noise=nm_.tolist(), tau2=tau2, gp=hyp, gp_after_sxc=hypC)

# write per exposure: everything the input had, plus the corrected models
off = np.concatenate([[0], np.cumsum([len(d['exp']) for d in D])])
for j, (f, d) in enumerate(zip(fs, D)):
    o = dict(d)
    for k, v in newmods.items(): o[k] = v[off[j]:off[j + 1]]
    np.savez_compressed(os.path.join(OUTD, os.path.basename(f)), **o)
json.dump(dict(bases=BASES, variants=VARIANTS, NXB=NXB, NYB=NYB, folds=[NFS, NFE], rho=RHO, fits=log,
               nights=int(len(np.unique(night)))), open(os.path.join(OUTD, 'stack_meta.json'), 'w'), indent=1,
          default=lambda x: x.tolist() if hasattr(x, 'tolist') else float(x))
print('wrote', len(fs), 'files to', OUTD)
