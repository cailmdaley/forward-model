"""Unbiased version of ablate.py. A per-exposure constant fitted on ~300 stars carries noise common to the whole
exposure, which adds a positive rho1 floor within one exposure's footprint. Here each exposure's reserve stars are
split in four: constants c1 from A1 and c2 from A2 (independent noise), applied to B1 and B2 respectively, and rho1 is
the cross-correlation B1 x B2 only, so neither constant's noise correlates with itself. Uncorrected models are
scored the same way (B1 x B2), so every row is comparable.
  python ablate2.py -> out/ablate2.npz"""
import numpy as np, treecorr
cfg = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='shot')
rng = np.random.default_rng(12)
def offsets(d, group, sel):
    key = np.unique(group, return_inverse=True)[1]; n = np.bincount(key[sel], None, key.max() + 1)
    return (np.stack([np.bincount(key[sel], d[sel, k], key.max() + 1) for k in range(3)], 1)/np.maximum(n, 1)[:, None])[key]
def resid(Ms, Mm):
    return Ms[:, 1]/Ms[:, 0] - Mm[:, 1]/Mm[:, 0], Ms[:, 2]/Ms[:, 0] - Mm[:, 2]/Mm[:, 0]
def score(tag, ra, dec, Ms, Mm, quart, exp, sharp, good, corr, out):
    if corr:
        d = Ms - Mm
        c1 = offsets(d, exp, good & (quart == 0)); c2 = offsets(d, exp, good & (quart == 1))
        Mm = Mm + np.where((quart == 2)[:, None], c1, c2)
    q1, q2 = resid(Ms, Mm)
    ok = good & np.isfinite(q1) & np.isfinite(q2) & (abs(q1) < 0.5) & (abs(q2) < 0.5)
    for sn, s in (('all', ok), ('sharp', ok & sharp)):
        b1, b2 = s & (quart == 2), s & (quart == 3)
        C1 = treecorr.Catalog(ra=ra[b1], dec=dec[b1], g1=q1[b1], g2=q2[b1], ra_units='deg', dec_units='deg')
        C2 = treecorr.Catalog(ra=ra[b2], dec=dec[b2], g1=q1[b2], g2=q2[b2], ra_units='deg', dec_units='deg')
        g = treecorr.GGCorrelation(**cfg); g.process(C1, C2)
        out[f'{tag}_{sn}'] = g.xip; out[f'{tag}_{sn}_err'] = np.sqrt(g.varxip); out['r'] = g.meanr
    r = out['r']; i1 = (r > 1) & (r < 5); i2 = (r > 10) & (r < 60); i3 = r > 60
    e = lambda k, i: np.sqrt((out[k + '_err'][i]**2).sum())/i.sum()
    print('%-26s rho1 1-5′ %.2e±%.0e  10-60′ %.2e±%.0e  >60′ %.2e±%.0e | sharp 10-60′ %.2e±%.0e' % (
        tag, out[f'{tag}_all'][i1].mean(), e(f'{tag}_all', i1), out[f'{tag}_all'][i2].mean(), e(f'{tag}_all', i2),
        out[f'{tag}_all'][i3].mean(), e(f'{tag}_all', i3), out[f'{tag}_sharp'][i2].mean(), e(f'{tag}_sharp', i2)), flush=True)
out = {}
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); Ms = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1); Mm = np.stack([Tp, p1*Tp, p2*Tp], 1)
good = np.isfinite(Ms).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
quart = rng.integers(0, 4, len(exp)); sharp = st['fwhm'][exp] < 0.6
for corr in (False, True):
    score('v2 psfex' + (' +exp const' if corr else ''), z['ra'], z['dec'], Ms, Mm, quart, exp, sharp, good, corr, out)
del z
R = np.load('/project/6001537/cmurray/is_it_all_psfex/refit_3320.npz')
exp = R['exp']; s = R['star'].astype(float); Ms = np.stack([s[:, 2], s[:, 0]*s[:, 2], s[:, 1]*s[:, 2]], 1)
u, inv = np.unique(exp, return_inverse=True)
Tmed = np.array([np.nanmedian(s[inv == i, 2]) for i in range(len(u))]); sharp = (2.3548*np.sqrt(Tmed/2))[inv] < 0.6
quart = rng.integers(0, 4, len(exp))
for mod in ('r1_cen', 'r1_pha', 'r07_cen', 'r07_pha'):
    m = R[mod].astype(float); Mm = np.stack([m[:, 2], m[:, 0]*m[:, 2], m[:, 1]*m[:, 2]], 1)
    good = np.isfinite(Ms).all(1) & np.isfinite(Mm).all(1) & (s[:, 5] == 0) & (m[:, 5] == 0)
    for corr in (False, True):
        score(f'refit {mod}' + (' +exp const' if corr else ''), R['ra'], R['dec'], Ms, Mm, quart, exp, sharp, good, corr, out)
np.savez('out/ablate2.npz', **out)
