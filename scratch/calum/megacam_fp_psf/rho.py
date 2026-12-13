"""Score model variants on held-out B stars: rho_1..rho_5 (TreeCorr, sky positions, all exposures together, so
pairs across overlapping exposures count, as in the survey statistic), and pair power inside one exposure at three
scales (same coarse cell, same CCD, whole exposure) for subsets: all, sharp seeing (FWHM < 0.6"), star-poor CCDs.
  python rho.py out/model_P2_K6.npz [variants...]  -> out/rho_<model>.npz"""
import sys, numpy as np, treecorr
mf = sys.argv[1]; M = np.load(mf)
variants = sys.argv[2:] or ['psfex', 'p_static', 'p_state', 'p_modes', 'h_corr', 'h_full', 'h_poly']
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
idx = M['idx']
# common mask: drop stars where any variant's residual blew up (an ill-conditioned per-exposure fit), same stars for all
bad = np.zeros(len(idx), bool)
for v in variants:
    r = M[v]; b = ~np.isfinite(r).all(1) | (abs(r[:, 0]) > 0.5) | (abs(r[:, 1]) > 0.5) | (abs(r[:, 2]) > 0.5)
    print('failures', v, int(b.sum()), 'exposures', len(np.unique(np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')['exp'][idx[b]])) if b.any() else 0, flush=True)
    bad |= b
keep = ~bad; idx = idx[keep]; quart = M['quart'][keep]
ra, dec = z['ra'][idx], z['dec'][idx]; exp = z['exp'][idx].astype(np.int64); ccd = z['ccd'][idx].astype(np.int64)
x, y = z['x'][idx], z['y'][idx]
s1 = (z['q1'] + z['p1'])[idx].astype(float); s2 = (z['q2'] + z['p2'])[idx].astype(float)
coarse = ccd*8 + np.clip((x/1024).astype(int), 0, 1)*4 + np.clip((y/1153).astype(int), 0, 3)
fwhm = st['fwhm'][exp]
nccd = np.bincount(exp*64 + ccd, None, (exp.max() + 1)*64)[exp*64 + ccd]   # B stars on this CCD in this exposure
subsets = {'all': np.ones(len(idx), bool), 'sharp': fwhm < 0.6, 'sparse': nccd <= np.percentile(nccd, 20)}
print('B stars', len(idx), {k: int(v.sum()) for k, v in subsets.items()}, 'sparse threshold', np.percentile(nccd, 20), flush=True)
cfg = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='shot', num_threads=None)
out = {}
def pairpow(a, key):
    """mean over distinct pairs within groups of a_i . a_j (a: n x 2 or n), noise-free."""
    a = a if a.ndim == 2 else a[:, None]
    u, inv = np.unique(key, return_inverse=True)
    s = np.stack([np.bincount(inv, a[:, j]) for j in range(a.shape[1])], 1); s2 = np.stack([np.bincount(inv, a[:, j]**2) for j in range(a.shape[1])], 1)
    n = np.bincount(inv); npair = (n*(n - 1)).sum()
    return float(((s**2 - s2).sum())/max(npair, 1))
for v in variants:
    r = M[v][keep].astype(float); q1, q2, dTT = r[:, 0], r[:, 1], r[:, 2]
    e1, e2 = s1 - q1, s2 - q2   # this variant's model ellipticity
    for sn, ss in subsets.items():
        q = np.stack([q1, q2], 1)[ss]
        for gn, key in (('cell', exp*1000 + coarse), ('ccd', exp*64 + ccd), ('exp', exp)):
            out[f'{v}_{sn}_pp_{gn}_q'] = pairpow(q, key[ss]); out[f'{v}_{sn}_pp_{gn}_dT'] = pairpow(dTT[ss], key[ss])
    # cross-correlate the two scoring quarters (B1 x B2): per-exposure fits for B1 and B2 come from independent stars
    b1, b2 = quart == 2, quart == 3
    cat = lambda m, g1, g2: treecorr.Catalog(ra=ra[m], dec=dec[m], g1=g1[m], g2=g2[m], ra_units='deg', dec_units='deg')
    F = {'q': (q1, q2), 'e': (e1, e2), 'w': (e1*dTT, e2*dTT)}
    for nm, (a, b) in {'rho1': ('q', 'q'), 'rho2': ('e', 'q'), 'rho3': ('w', 'w'), 'rho4': ('q', 'w'), 'rho5': ('e', 'w')}.items():
        g = treecorr.GGCorrelation(**cfg); g.process(cat(b1, *F[a]), cat(b2, *F[b]))
        if a != b:   # symmetrise the cross term
            g2_ = treecorr.GGCorrelation(**cfg); g2_.process(cat(b1, *F[b]), cat(b2, *F[a])); xi = (g.xip + g2_.xip)/2
        else: xi = g.xip
        out[f'{v}_{nm}'] = xi; out[f'{v}_{nm}_err'] = np.sqrt(g.varxip); out['r'] = g.meanr
    sel = subsets['sharp']
    g = treecorr.GGCorrelation(**cfg); g.process(cat(b1 & sel, q1, q2), cat(b2 & sel, q1, q2)); out[f'{v}_rho1_sharp'] = g.xip; out[f'{v}_rho1_sharp_err'] = np.sqrt(g.varxip)
    rr = out['r']; band = (rr > 10) & (rr < 60); bs = (rr > 1) & (rr < 5)
    print('%-9s rho1 1-5: %.3e  10-60: %.3e | sharp 10-60: %.3e | pp q cell/ccd/exp: %.2e %.2e %.2e | dT %.2e %.2e %.2e' % (
        v, out[f'{v}_rho1'][bs].mean(), out[f'{v}_rho1'][band].mean(), out[f'{v}_rho1_sharp'][band].mean(),
        out[f'{v}_all_pp_cell_q'], out[f'{v}_all_pp_ccd_q'], out[f'{v}_all_pp_exp_q'],
        out[f'{v}_all_pp_cell_dT'], out[f'{v}_all_pp_ccd_dT'], out[f'{v}_all_pp_exp_dT']), flush=True)
np.savez(mf.replace('model_', 'rho_'), **out)
