"""fp6 = fp5 with every size term a dilation (fp2-fp5 added size offsets to T alone, which also rounded the model's e and leaked
a PSF-ellipticity-shaped term into rho1).

fp5 = fp4 with the survey mean expressed as a FRACTION of each exposure's PSF moments (mean dT/T, mean e): fp4 added
it as a constant in absolute moment units, which over-corrects where T is small (sharp seeing) and made rho1 worse. The
prior mean and variance on c in each exposure scale with (that exposure's mean model T).

fp4 = fp3 with its review's fixes (9 Dec): the scale columns are centred on the fit stars' mean model moments, so c and
the scales are ~uncorrelated and a diagonal prior is fair (fp3 shrank the total offset ~10x too weakly once scale was on);
c is shrunk toward the survey mean, not zero; a 'mean' variant (the other fold's survey-mean offset only) separates what
any constant removes from what the hierarchy adds.

fp3 notes: fp2 with the review's fixes (9 Dec): the scoring now includes the model's own noise, as galaxies see it.

Same hierarchical correction to PSFEx in moment space (fixed parts and priors learned on the other night-fold; per-exposure
random terms ridge-fitted with prior = survey variance), but:
  - the offset c is shrunk with its own prior (estimated from c fitted alone), not left free;
  - the noise-dominated modes U are dropped;
  - two scorings. 'indep': fit on quarter 0 -> quarter 2, quarter 1 -> quarter 3, cross 2x3 (fit noise excluded: the
    expected, noise-free correction). 'shared': one fit on quarters 0+1 applied to both 2 and 3, cross 2x3, so the fit's
    noise is shared by both, as it is by every galaxy of an exposure. 'shared' is the galaxy-relevant number, for a fit
    on ~half of the reserve stars (~270 per exposure);
  - errors on differences between variants from one joint jackknife (treecorr.estimate_multi_cov), and size correlation
    reported with each variant's survey-mean dT/T removed (the constant offset reported separately).
  python fp6.py -> out/fp6.npz"""
import sys, time, numpy as np, treecorr
t0 = time.time(); K = 0; TEST = 'test' in sys.argv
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

def design(i, parts, U, cen=None):
    """rows: 3 per star (component-major within star). columns by part."""
    n = len(i); cols = []; names = []; cen = np.zeros(3) if cen is None else cen
    if 'c' in parts:
        for j in range(3):
            c = np.zeros((n, 3)); c[:, j] = 1; cols.append(c); names.append(('c', j))
    if 'scale' in parts:
        c = np.zeros((n, 3)); c[:, 0] = Mm[i, 0] - cen[0]; cols.append(c); names.append(('gamma', 0))
        c = np.zeros((n, 3)); c[:, 1:] = Mm[i, 1:] - cen[1:]; cols.append(c); names.append(('beta', 0))
    if 'U' in parts:
        for k in range(U.shape[1]):
            cols.append(U[coarse[i][:, None]*3 + np.arange(3)[None, :], k]); names.append(('U', k))
    if 'g' in parts:
        for cc in range(40):
            m = (ccd[i] == cc)
            for j in range(3):
                c = np.zeros((n, 3)); c[m, j] = 1; cols.append(c); names.append(('g', j))
    X = np.stack(cols, 2) if cols else np.zeros((n, 3, 0))
    X[:, 1:, :] += X[:, :1, :]*(Mm[i, 1:]/Mm[i, :1])[:, :, None]   # every size term is a dilation: e of the model unchanged
    return X, names

MU = {}
def fit(i, parts, U, S, tau2, ridge=True, cen=None):
    X, names = design(i, parts, U, cen); r = d[i] - (S[fine[i]] if S is not None else 0)
    if X.shape[2] == 0: return np.zeros(0), names
    W = 1/sig2
    A = np.einsum('nja,j,njb->ab', X, W, X); b = np.einsum('nja,j,nj->a', X, W, r)
    if ridge:
        T0 = Mm[i, 0].mean() if cen is None else cen[0]
        L = np.array([1/(tau2.get(nm, 1e30)*(T0**2 if nm[0] == 'c' else 1)) for nm in names]); A = A + np.diag(L); b = b + L*np.array([MU.get(nm, 0.)*T0 for nm in names])
    else:
        A = A + 1e-9*np.eye(len(names))*np.trace(A)/len(names)
    return np.linalg.solve(A, b), names

def predict(i, theta, names, parts, U, S, cen=None):
    X, _ = design(i, parts, U, cen); return np.einsum('nja,a->nj', X, theta) + (S[fine[i]] if S is not None else 0)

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
    C = (A.T @ B + B.T @ A)/2/len(es); w, V = np.linalg.eigh(C); U = V[:, ::-1][:, :K]
    print('fold %d: %d exposures, top mode eigenvalues %s' % (F, len(es), np.array2string(w[::-1][:K], precision=3)), flush=True)
    # priors: unregularised fit of c, scale, U on each half (all quarters), noise-free cov across exposures
    th = {0: [], 1: []}
    for e in es:
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]
        for hh in (0, 1):
            jj = ii[quart[ii] % 2 == hh]
            if len(jj) < 30: th[hh].append(None); continue
            t, names = fit(jj, ('c', 'scale'), U, S, {}, ridge=False, cen=Mm[jj].mean(0)); th[hh].append(np.append(t, Mm[ii, 0].mean()))
    ok = [k for k in range(len(es)) if th[0][k] is not None and th[1][k] is not None]
    T0 = np.array([th[0][k] for k in ok]); T1 = np.array([th[1][k] for k in ok]); TC = T0[:, -1]; T0, T1 = T0[:, :-1], T1[:, :-1]
    tau2 = {}; mu = {}
    for a, nm in enumerate(names):
        f = TC if nm[0] == 'c' else 1.     # c's prior, like its mean, as a fraction of the exposure's mean T
        cv = np.cov(T0[:, a]/f, T1[:, a]/f)[0, 1]; tau2[nm] = max(cv, 1e-6*np.var(T0[:, a]/f) + 1e-30)
        if nm[0] == 'c': mu[nm] = (np.mean(T0[:, a]/TC) + np.mean(T1[:, a]/TC))/2      # fractional: c / exposure mean T
    MU.clear(); MU.update(mu)
    cc = np.corrcoef(np.concatenate([T0, T1]).T); print('fold %d: c0-gamma corr %.2f, c1-beta %.2f, c2-beta %.2f; prior mean c %s' % (F, cc[0, 3], cc[1, 4], cc[2, 4], [f'{mu[("c", j)]:.2e}' for j in range(3)]), flush=True)
    # per-CCD offsets after the global part: noise-free variance per component
    gA, gB = [], []; okset = set(rng.choice(ok, min(4000, len(ok)), replace=False).tolist())
    for k, e in enumerate(es):
        if k not in okset: continue
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]; cn0 = Mm[ii].mean(0); t, nm2 = fit(ii, ('c', 'scale'), U, S, tau2, cen=cn0)
        res = d[ii] - predict(ii, t, nm2, ('c', 'scale'), U, S, cn0)
        for hh, L in ((0, gA), (1, gB)):
            m = quart[ii] % 2 == hh; cnt = np.bincount(ccd[ii][m], None, 40)
            L.append(np.stack([np.bincount(ccd[ii][m], res[m, j], 40) for j in range(3)], 1)/np.maximum(cnt, 1)[:, None] + np.where(cnt[:, None] > 2, 0, np.nan))
    gA, gB = np.concatenate(gA), np.concatenate(gB); ok2 = np.isfinite(gA).all(1) & np.isfinite(gB).all(1)
    for j in range(3):
        tau2[('g', j)] = max(np.cov(gA[ok2, j], gB[ok2, j])[0, 1], 1e-30)
    print('fold %d priors (sd): ' % F + ', '.join('%s%d %.2e' % (k[0], k[1], np.sqrt(v)) for k, v in tau2.items() if k[0] != 'U' or k[1] < 3), flush=True)
    return S, U, tau2, dict(mu)

variants = {'psfex': (), 'mean': ('mean',), 'c': ('c',), 'c+scale': ('c', 'scale'), 'S+c+scale': ('S', 'c', 'scale'), 'full (+ccd)': ('S', 'c', 'scale', 'g')}
Mfit = {(sc, v): Mm.copy() for v in variants for sc in ('indep', 'shared')}
for F in (0, 1):
    S, U, tau2, mu = learn(1 - F); MU.clear(); MU.update(mu); cmean = np.array([mu[('c', j)] for j in range(3)])
    for e in np.unique(exp[good & (sfold == F)]):
        ii = order[bnd[e]:bnd[e+1]]; ii = ii[good[ii]]
        jobs = [('indep', ii[quart[ii] == 0], ii[quart[ii] == 2]), ('indep', ii[quart[ii] == 1], ii[quart[ii] == 3]),
                ('shared', ii[quart[ii] <= 1], ii[quart[ii] >= 2])]
        for sc, jf, ja in jobs:
            if len(jf) < 20 or len(ja) == 0: continue
            for v, parts in variants.items():
                if not parts: continue
                if parts == ('mean',): Mfit[(sc, v)][ja] = Mm[ja] + Mm[jf, 0].mean()*(cmean + cmean[0]*np.c_[np.zeros(len(ja)), Mm[ja, 1:]/Mm[ja, :1]]); continue
                SS = S if 'S' in parts else None; pp = tuple(p for p in parts if p != 'S')
                cn0 = Mm[jf].mean(0); t, names = fit(jf, pp, U, SS, tau2, cen=cn0)
                Mfit[(sc, v)][ja] = Mm[ja] + predict(ja, t, names, pp, U, SS, cn0)
    print('fold %d fitted, %.0f s' % (F, time.time() - t0), flush=True)

cfg = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='jackknife')
sharp = st['fwhm'][exp] < 0.6
pool = np.where(good & (quart >= 2))[0]; sub = rng.choice(pool, min(400000, len(pool)), replace=False)
centers = treecorr.Catalog(ra=ra[sub], dec=dec[sub], ra_units='deg', dec_units='deg', npatch=20 if TEST else 100).patch_centers
out = {}
bins = {'1-5': lambda r: (r > 1) & (r < 5), '10-60': lambda r: (r > 10) & (r < 60), '>60': lambda r: r > 60}
res = {}
okall = good.copy()
for key, Mv in Mfit.items():
    e1 = Ms[:, 1]/Ms[:, 0] - Mv[:, 1]/Mv[:, 0]; e2 = Ms[:, 2]/Ms[:, 0] - Mv[:, 2]/Mv[:, 0]; dt = (Ms[:, 0] - Mv[:, 0])/Ms[:, 0]
    res[key] = (e1, e2, dt); okall &= np.isfinite(e1) & np.isfinite(e2) & (abs(e1) < 0.5) & (abs(e2) < 0.5) & (abs(dt) < 0.5)
cat = lambda b, **k: treecorr.Catalog(ra=ra[b], dec=dec[b], ra_units='deg', dec_units='deg', patch_centers=centers, **k)
def summarise(tag, objs, kind):
    cov = treecorr.estimate_multi_cov(objs, 'jackknife'); nb = 24
    xs = [o.xip if kind == 'gg' else o.xi for o in objs]; r = objs[0].meanr
    for bn, f in bins.items():
        i = f(r); w = np.zeros(nb*len(objs) if kind == 'kk' else 2*nb*len(objs))
        stride = nb if kind == 'kk' else 2*nb
        for a, v in enumerate(variants):
            wa = np.zeros_like(w); wa[a*stride:a*stride + nb][i] = 1/i.sum()
            m = xs[a][i].mean(); err = np.sqrt(wa @ cov @ wa)
            wb = np.zeros_like(w); wb[0:nb][i] = 1/i.sum(); dd = wa - wb
            out[f'{tag}|{v}|{bn}'] = (m, err, m - xs[0][i].mean(), np.sqrt(dd @ cov @ dd))
            if a > 0:
                wp = np.zeros_like(w); wp[(a-1)*stride:(a-1)*stride + nb][i] = 1/i.sum(); dp = wa - wp
                out[f'{tag}|{v}|{bn}|step'] = (m - xs[a-1][i].mean(), np.sqrt(dp @ cov @ dp))
    for a, v in enumerate(variants):
        print('%-28s %-12s ' % (tag, v) + ' | '.join('%s %.3e±%.1e (vs psfex %+.2e±%.1e%s)' % (bn, *out[f'{tag}|{v}|{bn}'],
              (', step %+.2e±%.1e' % out[f'{tag}|{v}|{bn}|step']) if a > 0 else '') for bn in bins), flush=True)
sharp = st['fwhm'][exp] < 0.6
for sc in ('indep', 'shared'):
    for sn, s in (('all', okall), ('sharp', okall & sharp)):
        b1, b2 = s & (quart == 2), s & (quart == 3); objs = []
        for v in variants:
            e1, e2, dt = res[(sc, v)]; g = treecorr.GGCorrelation(**cfg); g.process(cat(b1, g1=e1[b1], g2=e2[b1]), cat(b2, g1=e1[b2], g2=e2[b2])); objs.append(g)
        summarise(f'rho1 {sc} {sn}', objs, 'gg')
    b1, b2 = okall & (quart == 2), okall & (quart == 3); objs = []
    for v in variants:
        e1, e2, dt = res[(sc, v)]; mu = dt[okall & (quart >= 2)].mean(); out[f'size mean {sc}|{v}'] = mu
        k = treecorr.KKCorrelation(**cfg); k.process(cat(b1, k=dt[b1] - mu), cat(b2, k=dt[b2] - mu)); objs.append(k)
    print('survey-mean dT/T by variant (%s): ' % sc + ', '.join('%s %+.4f' % (v, out[f'size mean {sc}|{v}']) for v in variants))
    summarise(f'size-minus-mean {sc} all', objs, 'kk')
for key, (e1, e2, dt) in res.items():
    m = okall & (quart >= 2); out[f'rms {key[0]}|{key[1]}'] = (np.sqrt(np.mean(e1[m]**2 + e2[m]**2)), np.sqrt(np.mean(dt[m]**2)))
print('rms e, dT on scored stars: ' + '; '.join('%s %s %.5e %.5e' % (k[0], k[1], *out[f'rms {k[0]}|{k[1]}']) for k in res), flush=True)
np.savez('out/fp6.npz', **{k if isinstance(k, str) else '|'.join(k): np.array(v, dtype=object) for k, v in out.items()})
print('done %.0f s' % (time.time() - t0))
