"""Score the atmospheric thread's joint-model predictions (gp_preds_for_megacam.npz) at fit5's held-out c_test stars with
allstars.py's protocol: score stars = c_test & box-selected, halves A/B by c_hb; rho1 = A x B cross-correlation of
star - model e (one prediction per star, so any fit noise is shared, as galaxies see it); joint jackknife errors over 20
patches; also exposure-offset and per-CCD power <m_A m_B>. Run twice: all magnitudes, and r < 20.5 (the PSF lead's cut).
  python scoregp.py -> out/scoregp.npz
"""
import glob, time, numpy as np, treecorr
t0 = time.time(); rng = np.random.default_rng(7)
P = np.load('/project/6001537/cmurray/psf_atmosphere/out/gp_preds_for_megacam.npz')
models = [k[:-3] for k in P.files if k.endswith('_g1')]
key = {(e, r): i for i, (e, r) in enumerate(zip(P['expnum'], P['row']))}
cols = {k: [] for k in ('exp', 'ccd', 'ra', 'dec', 'mag', 'half', 'sel', 'star', 'pi')}
files = sorted(glob.glob('/scratch/cmurray/starsel/fit5/fit-*.npz'))
for ie, f in enumerate(files):
    z = np.load(f); en = int(f.split('-')[-1][:-4])
    anysel = np.zeros(len(z['all_ccd']), bool)
    for k in z.files:
        if k.startswith('all_sel_'): anysel |= z[k]
    meas = (z['all_MAG_AUTO'] > 16.5) & (z['all_MAG_AUTO'] < 22.5) & (z['all_g_match'] | anysel)
    sb = z['all_sel_box'][meas]; s = z['star']
    rows = np.flatnonzero(z['c_test'] & np.isfinite(s).all(1) & (s[:, 2] > 0))
    pi = np.array([key.get((en, r), -1) for r in rows]); rows, pi = rows[pi >= 0], pi[pi >= 0]
    n = len(rows); cols['exp'].append(np.full(n, ie)); cols['ccd'].append(z['c_ccd'][rows]); cols['ra'].append(z['c_XWIN_WORLD'][rows])
    cols['dec'].append(z['c_YWIN_WORLD'][rows]); cols['mag'].append(z['c_MAG_AUTO'][rows]); cols['half'].append((z['c_hb'][rows]//5) % 2)
    cols['sel'].append(sb[rows]); cols['star'].append(s[rows]); cols['pi'].append(pi)
D = {k: np.concatenate(v) for k, v in cols.items()}; ne = len(files); exp = D['exp']; s = D['star']
print('%d exposures, %d of %d predictions matched, %d box-selected; %.0f s' % (ne, len(exp), len(P['row']), D['sel'].sum(), time.time() - t0), flush=True)
res = {}
for m in models:
    g1, g2, T = P[m + '_g1'][D['pi']], P[m + '_g2'][D['pi']], P[m + '_T'][D['pi']]
    res[m] = np.stack([s[:, 0] - g1, s[:, 1] - g2, (s[:, 2] - T)/s[:, 2]], 1)
ok = D['sel'].copy()
for r in res.values(): ok &= np.isfinite(r).all(1) & (abs(r) < 0.5).all(1)
base = 'PX'; models = [base] + [m for m in models if m != base]
cfg = dict(min_sep=0.5, max_sep=120, nbins=16, sep_units='arcmin', bin_slop=0.3, var_method='jackknife')
cen = treecorr.Catalog(ra=D['ra'][ok], dec=D['dec'][ok], ra_units='deg', dec_units='deg', npatch=20, rng=rng).patch_centers
cat = lambda b, **k: treecorr.Catalog(ra=D['ra'][b], dec=D['dec'][b], ra_units='deg', dec_units='deg', patch_centers=cen, **k)
bins = {'1-5': (1, 5), '5-20': (5, 20), '20-60': (20, 60)}
nb = 300; boot = rng.integers(0, ne, (nb, ne)); out = {}
for cut, cm in (('all', ok), ('r<20.5', ok & (D['mag'] < 20.5))):
    A, B = cm & (D['half'] == 0), cm & (D['half'] == 1)
    objs = []; kks = []
    for m in models:
        r = res[m]
        g = treecorr.GGCorrelation(**cfg); g.process(cat(A, g1=r[A, 0], g2=r[A, 1]), cat(B, g1=r[B, 0], g2=r[B, 1])); objs.append(g)
        k = treecorr.KKCorrelation(**cfg); k.process(cat(A, k=r[A, 2]), cat(B, k=r[B, 2])); kks.append(k)
    for nm, ob, st in (('rho1', objs, 2*cfg['nbins']), ('size', kks, cfg['nbins'])):
        cov = treecorr.estimate_multi_cov(ob, 'jackknife'); rr = ob[0].meanr; val = (lambda o: o.xip) if nm == 'rho1' else (lambda o: o.xi)
        print('%s %s  (%d A, %d B stars)' % (nm, cut, A.sum(), B.sum()), flush=True)
        for bn, (lo, hi) in bins.items():
            i = (rr > lo) & (rr < hi); w0 = np.zeros(st*len(ob)); w0[:cfg['nbins']][i] = 1/i.sum(); row = []
            for a, m in enumerate(models):
                w = np.zeros_like(w0); w[a*st:a*st + cfg['nbins']][i] = 1/i.sum(); dd = w - w0
                v = val(ob[a])[i].mean(); v0 = val(ob[0])[i].mean()
                out[(nm, cut, m, bn)] = (v, np.sqrt(w @ cov @ w), v - v0, np.sqrt(dd @ cov @ dd))
                row.append('%s %.2e±%.1e (%+.0f±%.0f%%)' % (m, v, np.sqrt(w @ cov @ w), 100*(v - v0)/v0, 100*np.sqrt(dd @ cov @ dd)/abs(v0)))
            print('  %-6s ' % bn + ' | '.join(row), flush=True)
    # exposure-offset and per-CCD e power, with bootstrap over exposures
    for tag, grp, ng in (('exp', exp, ne), ('ccd', exp*40 + D['ccd'].astype(int), ne*40)):
        ge = np.arange(ng)//(ng//ne); row = []; p0 = None
        for m in models:
            r = res[m].copy()
            if tag == 'ccd':
                for j in range(3):
                    mu = np.bincount(exp[cm], r[cm, j], ne)/np.maximum(np.bincount(exp[cm], None, ne), 1); r[:, j] -= mu[exp]
            mm = []
            for msk in (A, B):
                cn = np.bincount(grp[msk], None, ng); mm.append((np.stack([np.bincount(grp[msk], r[msk, j], ng) for j in range(3)], 1)/np.maximum(cn, 1)[:, None], cn))
            (mA, nA), (mB, nB) = mm; v = (nA > 0) & (nB > 0)
            pe = np.bincount(ge, np.where(v, mA[:, 0]*mB[:, 0] + mA[:, 1]*mB[:, 1], 0), ne); nv = np.bincount(ge, v.astype(float), ne)
            if p0 is None: p0 = pe
            d = [(pe[b].sum() - p0[b].sum())/p0[b].sum() for b in boot]
            out[('epow', cut, tag, m)] = (pe.sum()/nv.sum(), (pe.sum() - p0.sum())/p0.sum(), np.std(d))
            row.append('%s %.2e (%+.0f±%.0f%%)' % (m, pe.sum()/nv.sum(), 100*(pe.sum() - p0.sum())/p0.sum(), 100*np.std(d)))
        print('e power %s %s | ' % (tag, cut) + ' | '.join(row), flush=True)
np.savez('out/scoregp.npz', **{'|'.join(k): np.array(v) for k, v in out.items()})
print('done %.0f s' % (time.time() - t0))
