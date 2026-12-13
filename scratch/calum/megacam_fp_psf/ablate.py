"""Which part of the per-exposure global correction matters, and does it survive a correctly rendered PSF stamp?

Correction: per exposure, the mean star-minus-model residual in (T, M1, M2) over half A of its reserve stars, added to
the model at half B (one constant per moment per exposure, shared by all CCDs). Optionally per CCD instead.
(1) v2.0.0 stars (stars_flat): PSFEx as released, + constant per exposure, + constant per CCD.
(2) The sibling's 3,320-exposure refit (is_it_all_psfex/refit_3320.npz, reserve stars, HSM in the same frame):
    models r1 (released .psf, sampling 1.0) and r07 (refit at 0.7), each drawn centred on the stamp (what galaxies get)
    or at the star's sub-pixel position; each with and without the per-exposure constant.
Scores on half B: rho1 (TreeCorr, sky), all and sharp (FWHM < 0.6"), plus the mean dT/T.
  python ablate.py -> out/ablate.npz"""
import numpy as np, treecorr
cfg = dict(min_sep=0.5, max_sep=300, nbins=24, sep_units='arcmin', bin_slop=0.3, var_method='shot')
rng = np.random.default_rng(11)
def correct(Ms, Mm, exp, half, group):
    """Ms, Mm: star and model moments (n x 3: T, M1, M2). Returns model + mean(A residual) per group."""
    d = Ms - Mm; key = np.unique(group, return_inverse=True)[1]; A = half == 0
    n = np.bincount(key[A], None, key.max() + 1)
    off = np.stack([np.bincount(key[A], d[A, k], key.max() + 1) for k in range(3)], 1)/np.maximum(n, 1)[:, None]
    return Mm + off[key]
def score(tag, ra, dec, Ms, Mm, sharp, out):
    e1s, e2s = Ms[:, 1]/Ms[:, 0], Ms[:, 2]/Ms[:, 0]; e1m, e2m = Mm[:, 1]/Mm[:, 0], Mm[:, 2]/Mm[:, 0]
    q1, q2, dT = e1s - e1m, e2s - e2m, (Ms[:, 0] - Mm[:, 0])/Ms[:, 0]
    ok = np.isfinite(q1) & np.isfinite(q2) & (abs(q1) < 0.5) & (abs(q2) < 0.5) & (abs(dT) < 0.5)
    for sn, s in (('all', ok), ('sharp', ok & sharp)):
        c = treecorr.Catalog(ra=ra[s], dec=dec[s], g1=q1[s], g2=q2[s], ra_units='deg', dec_units='deg')
        g = treecorr.GGCorrelation(**cfg); g.process(c)
        out[f'{tag}_{sn}'] = g.xip; out[f'{tag}_{sn}_err'] = np.sqrt(g.varxip); out['r'] = g.meanr
    r = out['r']; b1 = (r > 1) & (r < 5); b2 = (r > 10) & (r < 60); b3 = r > 60
    print('%-28s rho1 1-5′ %.3e  10-60′ %.3e  >60′ %.2e | sharp 10-60′ %.3e | mean dT/T %+.2e | n %d' % (
        tag, out[f'{tag}_all'][b1].mean(), out[f'{tag}_all'][b2].mean(), out[f'{tag}_all'][b3].mean(), out[f'{tag}_sharp'][b2].mean(), np.mean(dT[ok]), ok.sum()), flush=True)
out = {}
# (1) v2.0.0
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz'); st = np.load('out/exp_state.npz')
exp = z['exp'].astype(np.int64); ccd = z['ccd'].astype(np.int64)
q1, q2, dT, p1, p2, Tp = (z[k].astype(np.float64) for k in ('q1', 'q2', 'dT', 'p1', 'p2', 'Tp'))
sT = Tp/(1 - dT); Ms = np.stack([sT, (q1 + p1)*sT, (q2 + p2)*sT], 1); Mm = np.stack([Tp, p1*Tp, p2*Tp], 1)
good = np.isfinite(Ms).all(1) & (abs(dT) < 0.5) & (abs(q1) < 0.2) & (abs(q2) < 0.2)
half = rng.integers(0, 2, len(exp)); B = good & (half == 1)
sharp = st['fwhm'][exp] < 0.6
ra, dec = z['ra'], z['dec']
for tag, M in (('v2 psfex', Mm), ('v2 psfex+exp const', correct(Ms, Mm, exp, np.where(good, half, 2), exp)),
               ('v2 psfex+ccd const', correct(Ms, Mm, exp, np.where(good, half, 2), exp*64 + ccd))):
    score(tag, ra[B], dec[B], Ms[B], M[B], sharp[B], out)
del z, Ms, Mm
# (2) the 3,320-exposure refit
R = np.load('/project/6001537/cmurray/is_it_all_psfex/refit_3320.npz')
exp = R['exp']; s = R['star'].astype(float)
Ms = np.stack([s[:, 2], s[:, 0]*s[:, 2], s[:, 1]*s[:, 2]], 1)
half = rng.integers(0, 2, len(exp))
# FWHM per exposure from the stars' median T
u, inv = np.unique(exp, return_inverse=True)
Tmed = np.array([np.nanmedian(s[inv == i, 2]) for i in range(len(u))]); fwhm = 2.3548*np.sqrt(Tmed/2)
sharp = fwhm[inv] < 0.6
print('refit exposures', len(u), 'sharp', (fwhm < 0.6).sum(), 'stars', len(exp), flush=True)
for mod in ('r1_cen', 'r1_pha', 'r07_cen', 'r07_pha'):
    m = R[mod].astype(float); Mm = np.stack([m[:, 2], m[:, 0]*m[:, 2], m[:, 1]*m[:, 2]], 1)
    good = np.isfinite(Ms).all(1) & np.isfinite(Mm).all(1) & (s[:, 5] == 0) & (m[:, 5] == 0)
    hh = np.where(good, half, 2); B = good & (half == 1)
    score(f'refit {mod}', R['ra'][B], R['dec'][B], Ms[B], Mm[B], sharp[B], out)
    score(f'refit {mod}+exp const', R['ra'][B], R['dec'][B], Ms[B], correct(Ms, Mm, exp, hh, exp)[B], sharp[B], out)
np.savez('out/ablate.npz', **out)
