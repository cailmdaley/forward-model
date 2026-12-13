"""PSFEx itself on the twins' noisy star stamps, scored at galaxy points against the truth.

  python psfex_fit.py prep  SIMDIR WORKDIR      # write one LDAC catalogue per exposure and CCD
  (then psfex in the ShapePipe container on WORKDIR/*.cat with ShapePipe's own configuration; see job_psfex.sh)
  python psfex_fit.py score SIMDIR WORKDIR OUT.npz

Configuration: shapepipe workflow/config/cfis/default_0p7.psfex, unmodified (PIXEL basis, PSF_SAMPLING 0.7,
PSF_SIZE 73, PSFVAR_DEGREES 2 in XWIN/YWIN, one model per CCD). ShapePipe's vignets are 51x51; the sim's stamps are
33x33 (6.2"), so each is padded to 51 with Gaussian noise of its own sky variance. Stamps are scaled so the sky noise is
BKDEV ADU on every star (the header's SEXBKDEV), each star's flux then following its S/N, as in a real exposure; GAIN is
huge, so the only noise PSFEx sees is the sky noise the sim added. Stars: the real training selection.
The .psf model is read with galsim.des.DES_PSFEx, drawn on the pixel grid at each galaxy point and measured with HSM
as the truth was. Residual d = model - truth. Brighter-fatter is not in the stamps.
"""
import sys, glob, os, numpy as np, galsim, fitsio
from astropy.io import fits
sys.path.insert(0, '.')
import inputs as I
PIX = I.PIX; NV = 51; BKDEV = 10.0; OFF0 = 3000.0
# written by source-extractor (ShapePipe's default_exp.sex) on a small synthetic image: /scratch/cmurray/psfideal/v3s_psfex/tmpl.cat
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inputs_data', 'sextractor_ldac_template.cat')


def cen(stamp):
    """Adaptive-moment centroid of a 33x33 stamp, relative to its central pixel (array index 16)."""
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(stamp.astype(float)), strict=False)
    return (m.moments_centroid.x - 17, m.moments_centroid.y - 17) if not m.error_message else (0.0, 0.0)


def prep(simdir, work):
    os.makedirs(work, exist_ok=True)
    tmpl_head, tmpl_obj = fitsio.read(TEMPLATE, ext=1), fitsio.read(TEMPLATE, ext=2)
    head = tmpl_head.copy(); card = head['Field Header Card'][0]
    for j, l in enumerate(card):      # the template's background (2.96 ADU) would mis-weight every pixel
        if l.startswith('SEXBKDEV'): card[j] = ('SEXBKDEV= %20.12E / Median background RMS (ADU)' % BKDEV).ljust(80)
        if l.startswith('SEXBKGND'): card[j] = ('SEXBKGND= %20.12E / Median background level (ADU)' % 0.0).ljust(80)
    for f in sorted(glob.glob(simdir + '/stamps-*.npz')):
        e = os.path.basename(f)[7:-4]; z = np.load(os.path.join(simdir, 'sim-%s.npz' % e)); S = np.load(f)
        st, var = S['stamp'], S['var']
        tr = z['s_train'] & np.isfinite(z['s_noisy'][:, 2]) & np.isfinite(var) & (st.sum((1, 2)) != 0)
        rng = np.random.default_rng(int(e))
        for c in np.unique(z['s_ccd'][tr]):
            s = np.where(tr & (z['s_ccd'] == c))[0]
            if len(s) < 10:
                continue
            uc, vc = z['s_u'][s].mean(), z['s_v'][s].mean()
            vig = np.empty((len(s), NV, NV), np.float32); p = (NV - 33) // 2
            # as in data: one sky noise BKDEV per CCD (written to the header, which PSFEx weights pixels by), and each
            # star's flux set by its S/N. The sim's stamps are unit-flux with per-star noise, so scale by BKDEV/sigma.
            flux = BKDEV / np.sqrt(var[s]); tflux = flux * st[s].sum((1, 2))
            for k, i in enumerate(s):
                a = rng.normal(0, np.sqrt(var[i]), (NV, NV)); a[p:p + 33, p:p + 33] = st[i]
                vig[k] = a * flux[k]
            # XWIN from the stamp's adaptive centroid, as SExtractor's windowed centroid would be (PSFEx recentres at
            # load anyway, so this matters little; the sim's random sub-pixel offset is not saved).
            dxy = np.array([cen(st[i]) for i in s])
            x = np.round((z['s_u'][s] - uc) / PIX) + OFF0 + dxy[:, 0]; y = np.round((z['s_v'][s] - vc) / PIX) + OFF0 + dxy[:, 1]
            T = z['s_noisy'][s, 2]; snr = z['s_snr'][s]
            # a genuine SExtractor LDAC as the container: its header table and exact column layout (TEMPLATE below)
            d = np.resize(tmpl_obj, len(s)).copy()     # genuine rows, overwritten below
            d['VIGNET'] = vig; d['NUMBER'] = np.arange(1, len(s) + 1); d['EXT_NUMBER'] = 1
            for k2 in ('XWIN_IMAGE', 'X_IMAGE'): d[k2] = x
            for k2 in ('YWIN_IMAGE', 'Y_IMAGE'): d[k2] = y
            for k2 in ('FLUX_AUTO', 'FLUX_WIN'): d[k2] = tflux
            for k2 in ('FLUXERR_AUTO', 'FLUXERR_WIN'): d[k2] = tflux / snr
            d['FLUX_APER'] = tflux; d['FLUXERR_APER'] = tflux / snr
            d['FLUX_RADIUS'] = 0.5 * 2.355 * np.sqrt(T / 2) / PIX        # half-light radius of a Gaussian of size T, pixels
            d['FWHM_IMAGE'] = 2.355 * np.sqrt(T / 2) / PIX
            d['SNR_WIN'] = snr; d['ELONGATION'] = 1.05; d['FLAGS'] = 0
            fn = os.path.join(work, 'e%s_c%02d.cat' % (e, c))
            if os.path.exists(fn):
                os.remove(fn)
            with fitsio.FITS(fn, 'rw') as F:      # fitsio, not astropy: PSFEx segfaults on astropy-written LDAC tables
                F.write(None); F.write(head, extname='LDAC_IMHEAD'); F.write(d, extname='LDAC_OBJECTS')
            np.save(os.path.join(work, 'e%s_c%02d_centre.npy' % (e, c)), np.array([uc, vc]))
        print('prep', e, flush=True)


def hsm(im):
    m = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if m.error_message:
        return np.nan, np.nan, np.nan
    return m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma ** 2 * PIX ** 2


def score(simdir, work, out):
    import galsim.des
    from score import pairs, jack, WIDE
    acc = {q: [] for q in ('e', 'T')}; mean = []; names = []; nacc = []
    for f in sorted(glob.glob(simdir + '/stamps-*.npz')):
        e = os.path.basename(f)[7:-4]; z = np.load(os.path.join(simdir, 'sim-%s.npz' % e))
        gt = z['g_true'][:, :3].astype(float); gu, gv, gc = z['g_u'], z['g_v'], z['g_ccd']
        good = np.isfinite(gt).all(1) & (np.arange(len(gu)) % 2 == 1)
        P = np.full((len(gu), 3), np.nan); na = []
        for c in np.unique(gc[good]):
            pf = os.path.join(work, 'e%s_c%02d.psf' % (e, c))
            if not os.path.exists(pf):
                continue
            na.append((fits.getheader(pf, 1).get('ACCEPTED', -1), fits.getheader(pf, 1).get('LOADED', -1)))
            d = galsim.des.DES_PSFEx(pf); uc, vc = np.load(pf[:-4] + '_centre.npy')
            for i in np.where(good & (gc == c))[0]:
                pos = galsim.PositionD((gu[i] - uc) / PIX + OFF0, (gv[i] - vc) / PIX + OFF0)
                P[i] = hsm(d.getPSF(pos).drawImage(nx=33, ny=33, scale=1.0, method='no_pixel'))
        d = P[good] - gt[good]; dT = d[:, 2] / gt[good, 2]
        mean.append([np.nanmean(d[:, 0]), np.nanmean(d[:, 1]), np.nanmean(dT), np.isfinite(dT).mean()]); names.append(e)
        nacc.append(np.array(na).sum(0))
        acc['e'].append(pairs(gu[good], gv[good], d[:, :2])); acc['T'].append(pairs(gu[good], gv[good], dT[:, None]))
        print(e, 'psfex mean dg %+.1e %+.1e  dT/T %+.2e  ok %.3f  stars accepted/loaded %d/%d' % (*mean[-1], *nacc[-1]), flush=True)
    res = {'exps': np.array(names), 'psfex_mean': np.array(mean), 'accepted_loaded': np.array(nacc)}
    for q in ('e', 'T'):
        for k in WIDE:
            Sk = np.array([a[2][k][0] for a in acc[q]]); Nk = np.array([a[2][k][1] for a in acc[q]])
            res[f'psfex_{q}_{k}'], res[f'psfex_{q}_{k}_err'] = jack(Sk, Nk)
        print('psfex', q, ' '.join('%s %.2e±%.1e' % (k, res[f'psfex_{q}_{k}'], res[f'psfex_{q}_{k}_err']) for k in WIDE))
    np.savez(out, **res)


if __name__ == '__main__':
    {'prep': prep, 'score': score}[sys.argv[1]](*sys.argv[2:])
