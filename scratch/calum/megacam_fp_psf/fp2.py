"""PSFEx + a hierarchical correction: fixed parts learned across the survey, random parts fitted per exposure with
priors learned from the survey. Moment space: d = (T, e1 T, e2 T)_star - (same)_PSFEx, arcsec^2.

  d(x, e) = S(x)                       fixed: static map on fine cells (CCD x 4 x 8), shrunk toward 0 where stars are few
          + sum_k a_k(e) U_k(x)        fixed basis (leading noise-free modes of the per-exposure residual on coarse cells),
                                       random amplitudes
          + c(e)                       random: one offset per exposure (3 components)
          + gamma(e) T_psf, beta(e) (e T)_psf   random: size and ellipticity scaling of the PSFEx model itself
          + g(e, ccd)                  random: one offset per CCD (3 components)
Learning is out of fold: exposures are split by night in two; S, U and the prior variances tau^2 of every random term
come from the other fold. Per exposure, the random terms are a ridge (MAP) fit with penalty sigma^2 / tau^2, i.e. shrunk
by what the survey says they vary by. Fits use quarter 0 (applied to quarter 2) and quarter 1 (applied to quarter 3);
rho is the cross-correlation of quarters 2 x 3, so no fitted term's noise correlates with itself. Jackknife errors.
  python fp2.py [K=8] -> out/fp2.npz"""
import sys, time, numpy as np, treecorr
t0 = time.time(); K = int(sys.argv[1]) if len(sys.argv) > 1 else 8; TEST = 'test' in sys.argv
rng = np.random.default_rng(21)
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz'); mc = np.load('out/modecoef.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64); x, y = z['x'].astype(float), z['y'].astype(float)
ra, dec = z['ra'], z['dec']
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp')); del z
sT = Tp/(1 - dT); Ms = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1); Mm = np.stack([Tp, p1*Tp, p2*Tp], 1); d = Ms - Mm
good = np.isfinite(d).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2) & (ccd >= 0) & (ccd < 40)
N = len(exp); ne = exp.max() + 1
if TEST: good &= (exp % 40 == 0)
fine = ccd*32 + np.clip((x/512).astype(int), 0, 3)*8 + np.clip((y/576.5).astype(int), 0, 7); NF = 1280
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3); NC = 320
quart = rng.integers(0, 4, N)
night = mc['night']; un = np.unique(night); nf = dict(zip(un, rng.integers(0, 2, len(un)))); efold = np.array([nf[n] for n in night]); sfold = efold[exp]
order = np.argsort(exp, kind='stable'); bnd = np.searchsorted(exp[order], np.arange(ne + 1))
def emean(v, sel):
    n = np.bincount(exp[sel], None, ne); return np.stack([np.bincount(exp[sel], v[sel, j], ne) for j in range(v.shape[1])], 1)/np.maximum(n, 1)[:, None], n
r0 = d - emean(d, good)[0][exp]
sig2 = np.array([np.var(r0[good, j]) for j in range(3)]); print('per-star noise sd', np.sqrt(sig2), flush=True)

def design(i, parts, U):
    """rows: 3 per star (component-major within star). columns by part."""
    n = len(i); cols = []; names = []
    if 'c' in parts:
        for j in range(3):
            c = np.zeros((n, 3)); c[:, j] = 1; cols.append(c); names.append(('c', j))
    if 'scale' in parts:
        c = np.zeros((n, 3)); c[:, 0] = Mm[i, 0]; cols.append(c); names.append(('gamma', 0))
        c = np.zeros((n, 3)); c[:, 1:] = Mm[i, 1:]; cols.append(c); names.append(('beta', 0))
    if 'U' in parts:
        for k in range(U.shape[1]):
            cols.append(U[coarse[i][:, None]*3 + np.arange(3)[None, :], k]); names.append(('U', k))
    if 'g' in parts:
        for cc in range(40):
            m = (ccd[i] == cc)
            for j in range(3):
                c = np.zeros((n, 3)); c[m, j] = 1; cols.append(c); names.append(('g', j))
    return np.stack(cols, 2) if cols else np.zeros((n, 3, 0)), names   # (n, 3, p)

def fit(i, parts, U, S, tau2, ridge=True):
    X, names = design(i, parts, U); r = d[i] - (S[fine[i]] if S is not None else 0)
    if X.shape[2] == 0: return np.zeros(0), names
    W = 1/sig2
    A = np.einsum('nja,j,njb->ab', X, W, X); b = np.einsum('nja,j,nj->a', X, W, r)
    if ridge:
        A = A + np.diag([1/tau2.get(nm, 1e30) if nm[0] != 'c' else 1e-6/np.mean(sig2) for nm in names])
    else:
        A = A + 1e-9*np.eye(len(names))*np.trace(A)/len(names)
    return np.linalg.solve(A, b), names

def predict(i, theta, names, parts, U, S):
    X, _ = design(i, parts, U); return np.einsum('nja,a->nj', X, theta) + (S[fine[i]] if S is not None else 0)

def learn(F):
    """fixed parts and priors from fold F."""
    sel = good & (sfold == F)
    r = d - emean(d, sel)[0][exp]
    n = np.bincount(fine[sel], None, NF); S = np.stack([np.bincount(fine[sel], r[sel, j], NF) for j in range(3)], 1)/(n + 20)[:, None]
    r2 = r - S[fine]
    # coarse-cell per-exposure means on two halves, noise-free cross-covariance -> modes
    key = exp*NC + coarse; halves = []
    for hh in (0, 1):
        s = sel & (quart % 2 == hh); kk = key[s]; cnt = np.bincount(kk, None, ne*NC)
        M = np.stack([np.bincount(kk, r2[s, j], ne*NC) for j in range(3)], 1)/np.maximum(cnt, 1)[:, None]
        M[cnt == 0] = 0; halves.append(M.reshape(ne, NC*3))
    es = np.unique(exp[sel]); A, B = halves[0][es]/np.sqrt(sig2.mean()), halves[1][es]/np.sqrt(sig2.mean())
    C = (A.T @ B + B.T @ A)/2/len(es); w, V = np.linalg.eigh(C); U = V[:, ::-1][:, :K]*np.sqrt(sig2.mean())/np.sqrt(sig2.mean())
    print('fold %d: %d exposures, top mode eigenvalues %s' % (F, len(es), np.array2string(w[::-1][:K], precision=3)), flush=True)
    # priors: unregularised fit of c, scale, U on each half (all quarters), noise-free cov across exposures
    th = {0: [], 1: []}
    for e in es:
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]
        for hh in (0, 1):
            jj = ii[quart[ii] % 2 == hh]
            if len(jj) < 30: th[hh].append(None); continue
            t, names = fit(jj, ('c', 'scale', 'U'), U, S, {}, ridge=False); th[hh].append(t)
    ok = [k for k in range(len(es)) if th[0][k] is not None and th[1][k] is not None]
    T0 = np.array([th[0][k] for k in ok]); T1 = np.array([th[1][k] for k in ok])
    tau2 = {}
    for a, nm in enumerate(names):
        cv = np.cov(T0[:, a], T1[:, a])[0, 1]; tau2[nm] = max(cv, 1e-6*np.var(T0[:, a]) + 1e-30)
    # per-CCD offsets after the global part: noise-free variance per component
    gA, gB = [], []; okset = set(ok[:4000])
    for k, e in enumerate(es):
        if k not in okset: continue
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]; t, nm2 = fit(ii, ('c', 'scale', 'U'), U, S, tau2)
        res = d[ii] - predict(ii, t, nm2, ('c', 'scale', 'U'), U, S)
        for hh, L in ((0, gA), (1, gB)):
            m = quart[ii] % 2 == hh; cnt = np.bincount(ccd[ii][m], None, 40)
            L.append(np.stack([np.bincount(ccd[ii][m], res[m, j], 40) for j in range(3)], 1)/np.maximum(cnt, 1)[:, None] + np.where(cnt[:, None] > 2, 0, np.nan))
    gA, gB = np.concatenate(gA), np.concatenate(gB); ok2 = np.isfinite(gA).all(1) & np.isfinite(gB).all(1)
    for j in range(3):
        tau2[('g', j)] = max(np.cov(gA[ok2, j], gB[ok2, j])[0, 1], 1e-30)
    print('fold %d priors (sd): ' % F + ', '.join('%s%d %.2e' % (k[0], k[1], np.sqrt(v)) for k, v in tau2.items() if k[0] != 'U' or k[1] < 3), flush=True)
    return S, U, tau2

variants = {'psfex': (), 'c': ('c',), 'c+scale': ('c', 'scale'), 'S+c+scale': ('S', 'c', 'scale'),
            'S+c+scale+U': ('S', 'c', 'scale', 'U'), 'full (+ccd)': ('S', 'c', 'scale', 'U', 'g')}
Mfit = {v: Mm.copy() for v in variants}
for F in (0, 1):
    S, U, tau2 = learn(1 - F)
    for e in np.unique(exp[good & (sfold == F)]):
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]
        for qfit, qapp in ((0, 2), (1, 3)):
            jf, ja = ii[quart[ii] == qfit], ii[quart[ii] == qapp]
            if len(jf) < 20 or len(ja) == 0: continue
            for v, parts in variants.items():
                if not parts: continue
                SS = S if 'S' in parts else None; pp = tuple(p for p in parts if p != 'S')
                t, names = fit(jf, pp, U, SS, tau2)
                Mfit[v][ja] = Mm[ja] + predict(ja, t, names, pp, U, SS)
    print('fold %d fitted, %.0f s' % (F, time.time() - t0), flush=True)

cfg = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='jackknife')
sharp = st['fwhm'][exp] < 0.6
pool = np.where(good & (quart >= 2))[0]; sub = rng.choice(pool, min(400000, len(pool)), replace=False)
centers = treecorr.Catalog(ra=ra[sub], dec=dec[sub], ra_units='deg', dec_units='deg', npatch=20 if TEST else 100).patch_centers
out = {}
for v in variants:
    Mv = Mfit[v]; e1 = Ms[:, 1]/Ms[:, 0] - Mv[:, 1]/Mv[:, 0]; e2 = Ms[:, 2]/Ms[:, 0] - Mv[:, 2]/Mv[:, 0]; dt = (Ms[:, 0] - Mv[:, 0])/Ms[:, 0]
    ok = good & np.isfinite(e1) & np.isfinite(e2) & (abs(e1) < 0.5) & (abs(e2) < 0.5) & (abs(dt) < 0.5)
    line = []
    for sn, s in (('all', ok), ('sharp', ok & sharp)):
        b1, b2 = s & (quart == 2), s & (quart == 3)
        cat = lambda b, **k: treecorr.Catalog(ra=ra[b], dec=dec[b], ra_units='deg', dec_units='deg', patch_centers=centers, **k)
        g = treecorr.GGCorrelation(**cfg); g.process(cat(b1, g1=e1[b1], g2=e2[b1]), cat(b2, g1=e1[b2], g2=e2[b2]))
        r = g.meanr; out['r'] = r; cov = g.cov[:24, :24]
        for bn, i in (('1-5', (r > 1) & (r < 5)), ('10-60', (r > 10) & (r < 60)), ('>60', r > 60)):
            w = np.ones(i.sum())/i.sum(); out[f'{v}|{sn}|rho1|{bn}'] = (g.xip[i] @ w, np.sqrt(w @ cov[np.ix_(i, i)] @ w))
        out[f'{v}|{sn}|rho1'] = g.xip
        if sn == 'all':
            kk = treecorr.KKCorrelation(**cfg); kk.process(cat(b1, k=dt[b1]), cat(b2, k=dt[b2])); cv = kk.cov
            for bn, i in (('1-5', (r > 1) & (r < 5)), ('10-60', (r > 10) & (r < 60)), ('>60', r > 60)):
                w = np.ones(i.sum())/i.sum(); out[f'{v}|{sn}|size|{bn}'] = (kk.xi[i] @ w, np.sqrt(w @ cv[np.ix_(i, i)] @ w))
            out[f'{v}|{sn}|size'] = kk.xi
        line.append(sn + ' ' + ' '.join('%s %.2e±%.1e' % (bn, *out[f'{v}|{sn}|rho1|{bn}']) for bn in ('1-5', '10-60', '>60')))
    line.append('size ' + ' '.join('%s %.2e±%.1e' % (bn, *out[f'{v}|all|size|{bn}']) for bn in ('1-5', '10-60', '>60')))
    out[f'{v}|rms_e'] = np.sqrt(np.mean(e1[ok & (quart >= 2)]**2 + e2[ok & (quart >= 2)]**2)); out[f'{v}|rms_dt'] = np.sqrt(np.mean(dt[ok & (quart >= 2)]**2))
    print('%-14s rho1 %s | rms e %.4e dT %.4e' % (v, ' | '.join(line), out[f'{v}|rms_e'], out[f'{v}|rms_dt']), flush=True)
np.savez('out/fp2.npz', **{k if isinstance(k, str) else '|'.join(k): np.array(v, dtype=object) for k, v in out.items()})
print('done %.0f s' % (time.time() - t0))
