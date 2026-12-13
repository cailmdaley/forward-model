"""Image-level PSF models on the twins' noisy star stamps, scored at galaxy points against the truth.

  python piff_fit.py SIMDIR OUT.npz [EXP ...]

Needs stamps-EXP.npz beside sim-EXP.npz (sim.py with SAVE_STAMPS=1).  Models, each fitted per CCD on the
training stars' stamps (unit flux, Gaussian noise at the star's S/N, weight 1/var):
  psfex07   Piff PixelGrid at 0.7-pixel sampling (0.131"), 25x25, degree-2 polynomial in position: PSFEx's model
            as UNIONS runs it (PSF_SAMPLING 0.7, PSFVAR_DEGREES 2), fitted by Piff since nibi has no PSFEx binary
  pix10     the same at 1-pixel sampling, 19x19: Piff's usual per-CCD set-up
At each galaxy point the model is drawn on the 0.187" grid (33x33) and measured with HSM exactly as the truth was;
residual d = model - truth in (g1, g2, T/T_true - 1).  No colour term (neither code has one), so the chromatic
bias is included; brighter-fatter is not in the stamps.  Saves per-exposure means and the wide-bin pair sums.
"""
import sys, glob, os, numpy as np, galsim, piff
sys.path.insert(0, '.')
from score import pairs, jack, WIDE
import inputs as I

PIX = I.PIX
AT_STARS = os.environ.get('PIFF_AT') == 'stars'   # score at held-out stars (their own colours) instead of galaxy points
MODELS = {'psfex07': (0.7 * PIX, 25), 'pix10': (PIX, 19)}


def hsm(im):
    m = galsim.hsm.FindAdaptiveMom(im, strict=False, use_sky_coords=True)
    if m.error_message:
        return np.nan, np.nan, np.nan
    return m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma ** 2


def fit_ccd(stamps, var, u, v, scale, size):
    """Piff SimplePSF on one CCD; positions in pixels about the CCD's star centroid. Returns (psf, centre)."""
    wcs = galsim.PixelScale(PIX); uc, vc = u.mean(), v.mean()
    stars = []
    for a, s2, uu, vv in zip(stamps, var, u, v):
        x, y = (uu - uc) / PIX, (vv - vc) / PIX
        n = a.shape[0]; x0, y0 = int(np.floor(x)) - n // 2, int(np.floor(y)) - n // 2
        im = galsim.Image(a.astype(float), xmin=x0, ymin=y0, wcs=wcs)
        w = galsim.Image(np.full_like(a, 1 / s2, dtype=float), xmin=x0, ymin=y0, wcs=wcs)
        # the stamp was drawn about its own centre (plus a random sub-pixel offset Piff fits per star)
        stars.append(piff.Star(piff.StarData(im, im.true_center, weight=w), None))
    psf = piff.SimplePSF(piff.PixelGrid(scale, size), piff.BasisPolynomial(2), outliers=None, max_iter=10)
    psf.fit(stars, {0: wcs}, None)
    return psf, (uc, vc)


def main(simdir, out, exps):
    files = sorted(glob.glob(simdir + '/stamps-*.npz'))
    if exps:
        files = [f for f in files if os.path.basename(f)[7:-4] in exps]
    acc = {m: {q: [] for q in ('e', 'T')} for m in MODELS}; mean = {m: [] for m in MODELS}; names = []
    for f in files:
        e = os.path.basename(f)[7:-4]; names.append(e)
        z = np.load(os.path.join(simdir, 'sim-%s.npz' % e)); S = np.load(f)
        st, var = S['stamp'], S['var']
        tr = z['s_train'] & np.isfinite(z['s_noisy'][:, 2]) & np.isfinite(var) & (st.sum((1, 2)) != 0)
        gt = z['g_true'][:, :3].astype(float); gu, gv, gc = z['g_u'], z['g_v'], z['g_ccd']
        good = np.isfinite(gt).all(1) & (np.arange(len(gu)) % 2 == 1)      # the half score.py scores on
        if AT_STARS:   # noiseless truth at held-out stars: no colour difference between fit and score
            gt = z['s_true'][:, :3].astype(float); gu, gv, gc = z['s_u'], z['s_v'], z['s_ccd']
            good = np.isfinite(gt).all(1) & z['s_test'] & ~z['s_train']
        for m, (scale, size) in MODELS.items():
            P = np.full((len(gu), 3), np.nan)
            for c in np.unique(gc[good]):
                s = tr & (z['s_ccd'] == c); q = good & (gc == c)
                if s.sum() < 10:
                    continue
                psf, (uc, vc) = fit_ccd(st[s], var[s], z['s_u'][s], z['s_v'][s], scale, size)
                for i in np.where(q)[0]:
                    im = psf.draw((gu[i] - uc) / PIX, (gv[i] - vc) / PIX, chipnum=0, stamp_size=33)
                    P[i] = hsm(im)
            d = P[good] - gt[good]; dT = d[:, 2] / gt[good, 2]
            A = np.column_stack([d[:, :2]]); B = dT[:, None]
            mean[m].append([np.nanmean(d[:, 0]), np.nanmean(d[:, 1]), np.nanmean(dT), np.isfinite(dT).mean()])
            for q, X in (('e', A), ('T', B)):
                acc[m][q].append(pairs(gu[good], gv[good], X))
            print(e, m, 'mean dg %+.1e %+.1e  dT/T %+.2e  ok %.3f' % tuple(mean[m][-1]), flush=True)
    res = {'exps': np.array(names)}
    for m in MODELS:
        res[m + '_mean'] = np.array(mean[m])
        for q in ('e', 'T'):
            for k in WIDE:
                Sk = np.array([a[2][k][0] for a in acc[m][q]]); Nk = np.array([a[2][k][1] for a in acc[m][q]])
                res[f'{m}_{q}_{k}'], res[f'{m}_{q}_{k}_err'] = jack(Sk, Nk)
            print(m, q, ' '.join('%s %.2e±%.1e' % (k, res[f'{m}_{q}_{k}'], res[f'{m}_{q}_{k}_err']) for k in WIDE))
    np.savez(out, **res)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
