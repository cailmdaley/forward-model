"""ablate2 with honest errors, and a test of whether the per-exposure offset is a property of the model or of the stars.

(1) rho1, B1 x B2 cross with the per-exposure constant from A1 -> B1 and A2 -> B2 (as ablate2), errors by jackknife
    over 100 sky patches (k-means on the B stars), which carries the constants' noise coherent within an exposure.
    v2.0.0 PSFEx and the refit's r1_cen, r1_pha, r07_pha, each with and without the constant.
(2) Bright vs faint: per exposure, the offset estimated from stars brighter than the exposure's median SNR and from the
    fainter ones (disjoint). If the offset is a property of the PSF model, the two agree: noise-free correlation ~1 and
    ratio ~1. If it is a measurement effect on stars (noise bias, brighter-fatter), they differ.
  python ablate3.py -> out/ablate3.npz"""
import numpy as np, treecorr
rng = np.random.default_rng(13)
cfgj = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='jackknife')
def offsets(d, group, sel):
    key = np.unique(group, return_inverse=True)[1]; n = np.bincount(key[sel], None, key.max() + 1)
    return (np.stack([np.bincount(key[sel], d[sel, k], key.max() + 1) for k in range(3)], 1)/np.maximum(n, 1)[:, None])[key]
out = {}
def score(tag, ra, dec, Ms, Mm, quart, exp, sharp, good, corr, centers):
    if corr:
        d = Ms - Mm; c1 = offsets(d, exp, good & (quart == 0)); c2 = offsets(d, exp, good & (quart == 1))
        Mm = Mm + np.where((quart == 2)[:, None], c1, c2)
    q1 = Ms[:, 1]/Ms[:, 0] - Mm[:, 1]/Mm[:, 0]; q2 = Ms[:, 2]/Ms[:, 0] - Mm[:, 2]/Mm[:, 0]
    ok = good & np.isfinite(q1) & np.isfinite(q2)
    for sn, s in (('all', ok), ('sharp', ok & sharp)):
        b1, b2 = s & (quart == 2), s & (quart == 3)
        C1 = treecorr.Catalog(ra=ra[b1], dec=dec[b1], g1=q1[b1], g2=q2[b1], ra_units='deg', dec_units='deg', patch_centers=centers)
        C2 = treecorr.Catalog(ra=ra[b2], dec=dec[b2], g1=q1[b2], g2=q2[b2], ra_units='deg', dec_units='deg', patch_centers=centers)
        g = treecorr.GGCorrelation(**cfgj); g.process(C1, C2)
        r = g.meanr; out['r'] = r; out[f'{tag}_{sn}'] = g.xip; out[f'{tag}_{sn}_cov'] = g.cov[:24, :24]
        for bn, i in (('1-5', (r > 1) & (r < 5)), ('10-60', (r > 10) & (r < 60)), ('>60', r > 60)):
            w = np.ones(i.sum())/i.sum(); m = g.xip[i] @ w; e = np.sqrt(w @ g.cov[:24, :24][np.ix_(i, i)] @ w)
            out[f'{tag}_{sn}_{bn}'] = (m, e)
    print('%-26s ' % tag + ' | '.join('%s %s %.2e±%.1e' % (sn, bn, *out[f'{tag}_{sn}_{bn}']) for sn in ('all', 'sharp') for bn in ('1-5', '10-60', '>60')), flush=True)
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); snr = z['snr'].astype(float)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); Ms = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1); Mm = np.stack([Tp, p1*Tp, p2*Tp], 1)
good = np.isfinite(Ms).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
quart = rng.integers(0, 4, len(exp)); sharp = st['fwhm'][exp] < 0.6
sub = rng.choice(np.where(good)[0], 400000, replace=False)
centers = treecorr.Catalog(ra=z['ra'][sub], dec=z['dec'][sub], ra_units='deg', dec_units='deg', npatch=100).patch_centers
for corr in (False, True):
    score('v2 psfex' + (' +exp const' if corr else ''), z['ra'], z['dec'], Ms, Mm, quart, exp, sharp, good, corr, centers)
# (2) bright vs faint offsets, each split again in two halves for noise-free statistics
ne = exp.max() + 1
med = np.zeros(ne); o = np.argsort(exp); b = np.searchsorted(exp[o], np.arange(ne + 1))
for e in range(ne):
    s = snr[o[b[e]:b[e+1]]]; med[e] = np.median(s) if len(s) else np.nan
bright = snr > med[exp]; h = rng.integers(0, 2, len(exp)); d = (Ms - Mm)
def emean(sel, k):
    n = np.bincount(exp[sel], None, ne); return np.bincount(exp[sel], d[sel, k], ne)/np.maximum(n, 1), n
fw = st['fwhm']
for k, nm in ((1, 'dM1'), (2, 'dM2'), (0, 'dT')):
    (bA, nbA), (bB, nbB), (fA, nfA), (fB, nfB) = [emean(good & (bright == br) & (h == hh), k) for br in (True, False) for hh in (0, 1)]
    for sn, sel in (('all', np.ones(ne, bool)), ('sharp', fw < 0.6), ('rest', fw >= 0.6)):
        m = sel & (nbA > 5) & (nbB > 5) & (nfA > 5) & (nfB > 5)
        vb = np.cov(bA[m], bB[m])[0, 1]; vf = np.cov(fA[m], fB[m])[0, 1]
        cbf = (np.cov(bA[m], fA[m])[0, 1] + np.cov(bA[m], fB[m])[0, 1] + np.cov(bB[m], fA[m])[0, 1] + np.cov(bB[m], fB[m])[0, 1])/4
        out[f'bf_{nm}_{sn}'] = (vb, vf, cbf)
        print('bright/faint %-4s %-5s noise-free sd bright %.2e faint %.2e | corr %.2f | faint/bright slope %.2f | mean bright %+.2e faint %+.2e' % (
            nm, sn, np.sqrt(max(vb, 0)), np.sqrt(max(vf, 0)), cbf/np.sqrt(max(vb*vf, 1e-30)), cbf/vb if vb > 0 else np.nan, np.mean((bA[m] + bB[m])/2), np.mean((fA[m] + fB[m])/2)), flush=True)
del z
R = np.load('/project/6001537/cmurray/is_it_all_psfex/refit_3320.npz')
exp = R['exp']; s = R['star'].astype(float); Ms = np.stack([s[:, 2], s[:, 0]*s[:, 2], s[:, 1]*s[:, 2]], 1)
u, inv = np.unique(exp, return_inverse=True)
Tmed = np.array([np.nanmedian(s[inv == i, 2]) for i in range(len(u))]); sharp = (2.3548*np.sqrt(Tmed/2))[inv] < 0.6
quart = rng.integers(0, 4, len(exp))
centers = treecorr.Catalog(ra=R['ra'], dec=R['dec'], ra_units='deg', dec_units='deg', npatch=50).patch_centers
for mod in ('r1_cen', 'r1_pha', 'r07_pha'):
    m = R[mod].astype(float); Mm = np.stack([m[:, 2], m[:, 0]*m[:, 2], m[:, 1]*m[:, 2]], 1)
    good = np.isfinite(Ms).all(1) & np.isfinite(Mm).all(1) & (s[:, 5] == 0) & (m[:, 5] == 0)
    for corr in (False, True):
        score(f'refit {mod}' + (' +exp const' if corr else ''), R['ra'], R['dec'], Ms, Mm, quart, exp, sharp, good, corr, centers)
np.savez('out/ablate3.npz', **{k: np.array(v, dtype=object) if isinstance(v, tuple) else v for k, v in out.items()})
