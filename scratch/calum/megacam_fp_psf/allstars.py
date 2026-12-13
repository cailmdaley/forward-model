"""Does fitting the hierarchical correction on ALL stars (PSFEx's training stars included) beat fitting on a reserve-sized
subset? 140 exposures re-fitted by the star-selection thread (fit5, variant 'box' = run 1's selection at 0.7 px), where a
hashed fifth of candidates is held out of every PSFEx fit. Read only: /scratch/cmurray/starsel/fit5/fit-*.npz.

Fit sets (all exclude the held-out fifth):
  R20   a random 20% of PSFEx's training stars (~360 per exposure; production's reserve is ~20% of selected stars)
  ALL   every PSFEx training star (~1800)
  OUT   Gaia-clean stars PSFEx did not train on (no fit bias, but fewer)
Score set: held-out stars the box selection would have kept, split into halves A/B by hash. 'shared': one fit applied
to both halves (fit noise common, as galaxies see it); 'indep': fit on two disjoint halves of the fit set, one per score
half (noise-free ceiling). Corrections as fp3: c, c+scale, S+c+scale (S a static map in focal-plane cells learned on the
other exposure fold), +ccd; ridge priors from the fit set's two-half cross-covariance across exposures.
Metrics, with bootstrap over exposures: exposure-offset power <m_A m_B> (e and dT/T), per-CCD power, and rho1 / size
cross-correlation A x B by treecorr.

  python allstars.py [cen|pha] -> out/allstars_<render>.npz
"""
import sys, glob, os, time, numpy as np, treecorr
t0 = time.time(); REN = sys.argv[1] if len(sys.argv) > 1 else 'cen'
rng = np.random.default_rng(7)
cols = {k: [] for k in ('exp', 'ccd', 'ra', 'dec', 'xfp', 'yfp', 'ms', 'mm', 'train', 'test', 'gclean', 'selbox', 'half', 'mag', 'row')}
files = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
for ie, f in enumerate(files):
    z = np.load(f)
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    assert meas.sum() == len(z['c_ccd'])
    sb = z['all_sel_box'][meas]; s, m = z['star'], z[f'box_{REN}']
    ok = np.isfinite(s).all(1) & np.isfinite(m).all(1) & (s[:, 2] > 0) & (m[:, 2] > 0)
    n = ok.sum()
    cols['exp'].append(np.full(n, ie)); cols['ccd'].append(z['c_ccd'][ok]); cols['ra'].append(z['c_XWIN_WORLD'][ok]); cols['dec'].append(z['c_YWIN_WORLD'][ok])
    cols['xfp'].append(z['xfp'][ok]); cols['yfp'].append(z['yfp'][ok]); cols['mag'].append(z['c_MAG_AUTO'][ok])
    cols['ms'].append(np.stack([s[ok, 2], s[ok, 0]*s[ok, 2], s[ok, 1]*s[ok, 2]], 1)); cols['mm'].append(np.stack([m[ok, 2], m[ok, 0]*m[ok, 2], m[ok, 1]*m[ok, 2]], 1))
    cols['train'].append(sb[ok] & ~z['c_test'][ok]); cols['test'].append(z['c_test'][ok]); cols['gclean'].append(z['c_g_clean'][ok]); cols['selbox'].append(sb[ok])
    cols['half'].append((z['c_hb'][ok] // 5) % 2); cols['row'].append(np.flatnonzero(ok))
D = {k: np.concatenate(v) for k, v in cols.items()}; del cols
exp, ccd, Ms, Mm = D['exp'], D['ccd'].astype(int), D['ms'], D['mm']; d = Ms - Mm; ne = len(files); N = len(exp)
print('%d exposures, %d stars; per exposure: train %.0f, test-sel %.0f, out %.0f; load %.0f s' % (ne, N, D['train'].sum()/ne,
      (D['test'] & D['selbox']).sum()/ne, (D['gclean'] & ~D['selbox'] & ~D['test']).sum()/ne, time.time() - t0), flush=True)
# a 20% subset of training stars, and two disjoint halves of every fit set
u = rng.random(N); fitsets = {'ALL': D['train'], 'R20': D['train'] & (u < 0.2)}   # OUT (Gaia stars PSFEx rejected) dropped: saturated and blended, mean dT +9%
fhalf = rng.integers(0, 2, N)
score = D['test'] & D['selbox']; A, B = score & (D['half'] == 0), score & (D['half'] == 1)
# focal-plane cells for the static map: 40 CCDs x 2 x 4
xr = np.clip(((D['xfp'] - D['xfp'].min())/(np.ptp(D['xfp']) + 1)*20).astype(int), 0, 19)
yr = np.clip(((D['yfp'] - D['yfp'].min())/(np.ptp(D['yfp']) + 1)*16).astype(int), 0, 15); cell = xr*16 + yr; NCL = 320
efold = rng.integers(0, 2, ne)[exp]
order = np.argsort(exp, kind='stable'); bnd = np.searchsorted(exp[order], np.arange(ne + 1))
idx_e = [order[bnd[e]:bnd[e+1]] for e in range(ne)]

def design(i, parts, cen=None):
    """scale columns are centred on the fit stars' mean model moments (cen), so they are ~orthogonal to c (review of fp3)."""
    n = len(i); cen = np.zeros(3) if cen is None else cen; cols = []; names = []
    if 'c' in parts:
        for j in range(3):
            c = np.zeros((n, 3)); c[:, j] = 1; cols.append(c); names.append(('c', j))
    if 'scale' in parts:
        c = np.zeros((n, 3)); c[:, 0] = Mm[i, 0] - cen[0]; cols.append(c); names.append(('gamma', 0))
        c = np.zeros((n, 3)); c[:, 1:] = Mm[i, 1:] - cen[1:]; cols.append(c); names.append(('beta', 0))
    if 'g' in parts:
        for cc in range(40):
            mk = ccd[i] == cc
            for j in range(3):
                c = np.zeros((n, 3)); c[mk, j] = 1; cols.append(c); names.append(('g', j))
    X = np.stack(cols, 2) if cols else np.zeros((n, 3, 0))
    X[:, 1:, :] += X[:, :1, :]*(Mm[i, 1:]/Mm[i, :1])[:, :, None]   # every size term is a dilation: e of the model unchanged
    return X, names

MU = {}   # prior means: the survey-mean offset c (review of fp3: zero-centred priors left part of the mean in)
def fit(i, parts, S, tau2, sig2, ridge=True, cen=None):
    X, names = design(i, parts, cen); r = d[i] - (S[cell[i]] if S is not None else 0); W = 1/sig2
    Amat = np.einsum('nja,j,njb->ab', X, W, X); b = np.einsum('nja,j,nj->a', X, W, r)
    if ridge:
        L = np.array([1/(tau2.get(nm, 1e30)*(cen[0]**2 if nm[0] == 'c' else 1)) for nm in names]); Amat = Amat + np.diag(L); b = b + L*np.array([MU.get(nm, 0.)*cen[0] for nm in names])   # MU fractional
    else: Amat = Amat + 1e-9*np.eye(len(names))*np.trace(Amat)/len(names)
    return np.linalg.solve(Amat, b), names

def predict(i, th, parts, S, cen=None):
    X, _ = design(i, parts, cen); return np.einsum('nja,a->nj', X, th) + (S[cell[i]] if S is not None else 0)

def learn(fs):
    """per-star noise, static maps per exposure fold (learned on the other fold), priors: all from the fit set only."""
    em = np.zeros((ne, 3)); cnt = np.bincount(exp[fs], None, ne)
    for j in range(3): em[:, j] = np.bincount(exp[fs], d[fs, j], ne)/np.maximum(cnt, 1)
    r0 = d - em[exp]; sig2 = np.array([np.var(r0[fs, j]) for j in range(3)])
    Smaps = {}
    for F in (0, 1):
        s = fs & (efold != F); n = np.bincount(cell[s], None, NCL)
        Smaps[F] = np.stack([np.bincount(cell[s], r0[s, j], NCL) for j in range(3)], 1)/(n + 20)[:, None]
    th = {0: [], 1: []}; tau2 = {}
    for e in range(ne):
        ii = idx_e[e]; ii = ii[fs[ii]]
        for hh in (0, 1):
            jj = ii[fhalf[ii] == hh]
            t, names = fit(jj, ('c', 'scale'), None, {}, sig2, ridge=False, cen=Mm[jj].mean(0)); th[hh].append(t/np.array([Mm[jj, 0].mean()]*3 + [1, 1]))
    T0, T1 = np.array(th[0]), np.array(th[1])   # c as a fraction of the exposure's mean model T, so the prior scales with seeing
    MU.clear()
    for a, nm in enumerate(names):   # centred scale columns: c and the scales are ~uncorrelated, so a diagonal prior is fair
        tau2[nm] = max(np.cov(T0[:, a], T1[:, a])[0, 1], 1e-6*np.var(T0[:, a]) + 1e-30)
        if nm[0] == 'c': MU[nm] = (T0[:, a].mean() + T1[:, a].mean())/2
    cc = np.corrcoef(np.concatenate([T0, T1]).T); print('  c0-gamma corr %.2f, c1-beta %.2f, c2-beta %.2f' % (cc[0, 3], cc[1, 4], cc[2, 4]), flush=True)
    gA, gB = [], []
    for e in range(ne):
        ii = idx_e[e]; ii = ii[fs[ii]]; cn0 = Mm[ii].mean(0); t, _ = fit(ii, ('c', 'scale'), None, tau2, sig2, cen=cn0); res = d[ii] - predict(ii, t, ('c', 'scale'), None, cn0)
        for hh, L in ((0, gA), (1, gB)):
            mk = fhalf[ii] == hh; cn = np.bincount(ccd[ii][mk], None, 40)
            L.append(np.stack([np.bincount(ccd[ii][mk], res[mk, j], 40) for j in range(3)], 1)/np.maximum(cn, 1)[:, None] + np.where(cn[:, None] > 2, 0, np.nan))
    gA, gB = np.concatenate(gA), np.concatenate(gB); ok = np.isfinite(gA).all(1) & np.isfinite(gB).all(1)
    for j in range(3): tau2[('g', j)] = max(np.cov(gA[ok, j], gB[ok, j])[0, 1], 1e-30)
    return sig2, Smaps, tau2

variants = {'psfex': (), 'c': ('c',), 'c+scale': ('c', 'scale'), 'S+c+scale': ('S', 'c', 'scale'), 'full (+ccd)': ('S', 'c', 'scale', 'g')}
Mfit = {}
PRI = {}
if 'dump' in sys.argv:
    # For the joint model with atmospheric-psf-coherence-and-model: fit the 'full (+ccd)' correction on ALL of each exposure's
    # PSFEx training stars (never the held-out fifth) and write it at every measured star (fit5's c_* rows).
    fs = D['train']; sig2, Smaps, tau2 = learn(fs); corr = np.full((N, 3), np.nan); parts = ('c', 'scale', 'g')
    for e in range(ne):
        ii = idx_e[e]; jf = ii[fs[ii]]; S = Smaps[efold[ii[0]]]; cn0 = Mm[jf].mean(0)
        t, _ = fit(jf, parts, S, tau2, sig2, cen=cn0); corr[ii] = predict(ii, t, parts, S, cn0)
    Mc = Mm + corr
    expnum = np.array([int(os.path.basename(f)[4:-4]) for f in files])
    np.savez('out/fit5_corr_%s.npz' % REN, expnum=expnum, exp=exp.astype(np.int16), row=D['row'].astype(np.int32),
             model_T=Mc[:, 0], model_g1=Mc[:, 1]/Mc[:, 0], model_g2=Mc[:, 2]/Mc[:, 0], delta=corr.astype(np.float32),
             psfex_T=Mm[:, 0], psfex_g1=Mm[:, 1]/Mm[:, 0], psfex_g2=Mm[:, 2]/Mm[:, 0], train=D['train'], test=D['test'],
             readme=np.array('fp6-style correction to fit5 PSFEx variant box_%s, fitted per exposure on all PSFEx training stars '
                             '(c_test never used), applied at every measured star. Row r of exposure i is fit-<expnum[i]>.npz c_* row '
                             'row[r] (stars with failed moments dropped). model_* = corrected PSF (T in HSM units, g = HSM shear); '
                             'delta = correction in (T, g1 T, g2 T). Static map learned on the other half of the exposures; priors from '
                             'ALL training stars; per-CCD prior is ~0 on training stars, so g terms are inert.' % REN))
    print('dumped', N, 'stars; rms delta', np.sqrt(np.nanmean(corr**2, 0))); sys.exit()
for fsn, fs in fitsets.items():
    sig2, Smaps, tau2 = learn(fs)
    if fsn == 'ALL': PRI = (dict(tau2), dict(MU))
    else: tau2 = dict(PRI[0]); MU.clear(); MU.update(PRI[1])    # R20 shares ALL's better-measured priors (same stars)
    print('%s: per-star sd %s; prior sd ' % (fsn, np.array2string(np.sqrt(sig2), precision=4)) + ', '.join('%s%d %.2e' % (k[0], k[1], np.sqrt(v)) for k, v in tau2.items()) + '; prior mean c ' + ', '.join('%.2e' % MU[('c', j)] for j in range(3)), flush=True)
    for sc in ('shared', 'indep'):
        for v in variants: Mfit[(fsn, sc, v)] = Mm.copy()
    for e in range(ne):
        ii = idx_e[e]; jf = ii[fs[ii]]; S = Smaps[efold[ii[0]]] if len(ii) else None
        jobs = [('shared', jf, ii[A[ii] | B[ii]]), ('indep', jf[fhalf[jf] == 0], ii[A[ii]]), ('indep', jf[fhalf[jf] == 1], ii[B[ii]])]
        for sc, jj, ja in jobs:
            if len(jj) < 10 or len(ja) == 0: continue
            for v, parts in variants.items():
                if not parts: continue
                SS = S if 'S' in parts else None; pp = tuple(p for p in parts if p != 'S')
                cn0 = Mm[jj].mean(0); t, _ = fit(jj, pp, SS, tau2, sig2, cen=cn0); Mfit[(fsn, sc, v)][ja] = Mm[ja] + predict(ja, t, pp, SS, cn0)
    print('%s fitted, %.0f s' % (fsn, time.time() - t0), flush=True)

# residuals as galaxies see them: e = g_star - g_model, dT/T
res = {}
for key, Mv in Mfit.items():
    res[key] = np.stack([Ms[:, 1]/Ms[:, 0] - Mv[:, 1]/Mv[:, 0], Ms[:, 2]/Ms[:, 0] - Mv[:, 2]/Mv[:, 0], (Ms[:, 0] - Mv[:, 0])/Ms[:, 0]], 1)
okall = score.copy()
for r in res.values(): okall &= np.isfinite(r).all(1) & (abs(r) < 0.5).all(1)
Aok, Bok = A & okall, B & okall
nb = 300; boot = rng.integers(0, ne, (nb, ne))
def power(r, grp, ngrp):
    """per-group <m_A m_B>: e power (e1 e1 + e2 e2) and size power, returned per exposure (summed over groups / groups)."""
    out = []
    for mask in (Aok, Bok):
        cn = np.bincount(grp[mask], None, ngrp); out.append(np.stack([np.bincount(grp[mask], r[mask, j], ngrp) for j in range(3)], 1)/np.maximum(cn, 1)[:, None]); out.append(cn)
    mA, nA, mB, nB = out; v = (nA > 0) & (nB > 0)
    pe = np.where(v, mA[:, 0]*mB[:, 0] + mA[:, 1]*mB[:, 1], 0); pt = np.where(v, mA[:, 2]*mB[:, 2], 0)
    ge = grp_exp(ngrp)
    return np.bincount(ge, pe, ne), np.bincount(ge, pt, ne), np.bincount(ge, v.astype(float), ne)
def grp_exp(ngrp): return np.arange(ngrp)//(ngrp//ne)
out = {}
cg = exp*40 + ccd
for key, r in res.items():
    rc = r.copy()      # per-CCD power with each exposure's own score mean removed: the CCD-scale part alone
    for j in range(3):
        cn = np.bincount(exp[okall], None, ne); mu = np.bincount(exp[okall], r[okall, j], ne)/np.maximum(cn, 1); rc[:, j] = r[:, j] - mu[exp]
    for tag, (rr, grp, ng) in {'exp': (r, exp, ne), 'ccd': (rc, cg, ne*40)}.items():
        pe, pt, nv = power(rr, grp, ng); out[(key, tag)] = (pe, pt, nv)
def stat(pe, nv): return pe.sum()/nv.sum(), np.std([pe[b].sum()/nv[b].sum() for b in boot])
lines = []
for tag in ('exp', 'ccd'):
    for comp, ci in (('e', 0), ('dT', 1)):
        for fsn in fitsets:
            for sc in ('shared', 'indep'):
                base = out[((fsn, sc, 'psfex'), tag)]; s0 = base[ci]/1
                row = []
                for v in variants:
                    pe, pt, nv = out[((fsn, sc, v), tag)]; p = (pe, pt)[ci]
                    m, er = stat(p, nv); dm = [(p[b].sum() - s0[b].sum())/nv[b].sum() for b in boot]
                    row.append('%s %.2e±%.1e (%+.0f±%.0f%%)' % (v, m, er, 100*(p.sum() - s0.sum())/s0.sum(), 100*np.std(dm)/(s0.sum()/nv.sum())))
                    out[('summary', tag, comp, fsn, sc, v)] = (m, er, (p.sum() - s0.sum())/nv.sum(), np.std(dm))
                lines.append('%-4s %-2s %-4s %-6s ' % (tag, comp, fsn, sc) + ' | '.join(row))
print('\n'.join(lines), flush=True)

# does the fit set see the same offset as the score stars? slope of score-star mean on fit-set mean across exposures
for fsn, fs in fitsets.items():
    for j, nm in enumerate(('e1', 'e2', 'dT')):
        r = res[(fsn, 'shared', 'psfex')][:, j]; mf = np.bincount(exp[fs], r[fs], ne)/np.maximum(np.bincount(exp[fs], None, ne), 1)
        mA = np.bincount(exp[Aok], r[Aok], ne)/np.maximum(np.bincount(exp[Aok], None, ne), 1); mB = np.bincount(exp[Bok], r[Bok], ne)/np.maximum(np.bincount(exp[Bok], None, ne), 1)
        mf0 = mf - mf.mean(); sl = (mf0 @ (mA - mA.mean()))/(mf0 @ mf0); sB = np.mean((mA - mA.mean())*(mB - mB.mean()))
        print('%s %s: mean fit-set residual %+.2e, score %+.2e; slope score-on-fit %.2f; cov(fit, score) %.2e vs score A x B %.2e' % (fsn, nm, mf.mean(), (mA.mean() + mB.mean())/2, sl, np.mean(mf0*(mA - mA.mean())), sB), flush=True)

# rho1 and size A x B by treecorr on the score stars
cfg = dict(min_sep=0.5, max_sep=120, nbins=16, sep_units='arcmin', bin_slop=0.3, var_method='jackknife')
cen = treecorr.Catalog(ra=D['ra'][okall], dec=D['dec'][okall], ra_units='deg', dec_units='deg', npatch=20, rng=rng).patch_centers
cat = lambda b, **k: treecorr.Catalog(ra=D['ra'][b], dec=D['dec'][b], ra_units='deg', dec_units='deg', patch_centers=cen, **k)
bins = {'1-5': (1, 5), '5-20': (5, 20), '20-60': (20, 60)}
for fsn in fitsets:
    objs = []
    for v in variants:
        r = res[(fsn, 'shared', v)]; g = treecorr.GGCorrelation(**cfg); g.process(cat(Aok, g1=r[Aok, 0], g2=r[Aok, 1]), cat(Bok, g1=r[Bok, 0], g2=r[Bok, 1])); objs.append(g)
    cov = treecorr.estimate_multi_cov(objs, 'jackknife'); rr = objs[0].meanr; st = 2*cfg['nbins']
    row = []
    for bn, (lo, hi) in bins.items():
        i = (rr > lo) & (rr < hi); w0 = np.zeros(st*len(objs)); w0[:cfg['nbins']][i] = 1/i.sum()
        for a, v in enumerate(variants):
            w = np.zeros_like(w0); w[a*st:a*st + cfg['nbins']][i] = 1/i.sum(); dd = w - w0
            m = objs[a].xip[i].mean(); out[('rho1', fsn, v, bn)] = (m, np.sqrt(w @ cov @ w), m - objs[0].xip[i].mean(), np.sqrt(dd @ cov @ dd))
        row.append(bn + ': ' + ', '.join('%s %.2e (%+.1e±%.1e)' % (v, out[('rho1', fsn, v, bn)][0], *out[('rho1', fsn, v, bn)][2:]) for v in variants))
    print('rho1 %s shared | ' % fsn + ' | '.join(row), flush=True)
np.savez('out/allstars_%s.npz' % REN, **{'|'.join(map(str, k)) if isinstance(k, tuple) else k: np.array(v, dtype=object) for k, v in out.items() if k[0] in ('summary', 'rho1')})
print('done %.0f s' % (time.time() - t0))
