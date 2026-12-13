"""Run legacypipe DR10.0.1's own detection, blob segmentation and one_blob fit on simulated exposures.

Settings are those of the DR10 south production command line (tractor header CMDLINE of
tractor-0001m002.fits): bands g,r,i,z, nsatur 2, no iterative detection, no reoptimisation,
nsigma 6, saddle 0.1 / 2, blob_dilate default (8), apodize 10, Hybrid(Normalized PixelizedPsfEx)
PSF evaluated at the source's CCD position.
"""
import numpy as np


class ImObj:
    """The few attributes of a LegacySurveyImage that one_blob reads."""
    def __init__(self, name, band, fwhm_pix, sig1):
        self.name, self.band, self.fwhm, self.sig1 = name, band, fwhm_pix, sig1
        self.psfnorm = self.galnorm = None


def read_psfex(fn, expnum, ccdname, x, y):
    """HybridPixelizedPSF(NormalizedPixelizedPsfEx) at CCD pixel (x, y), as legacypipe.image.read_psf_model,
    and the pixelized PSF image there (for rendering the truth)."""
    from astrometry.util.fits import fits_table
    from tractor import PsfExModel
    from tractor.psf import HybridPixelizedPSF, NCircularGaussianPSF
    from legacypipe.image import NormalizedPixelizedPsfEx
    T = fits_table(fn)
    I = np.flatnonzero((T.expnum == expnum) & np.array([c.strip() == ccdname for c in T.ccdname]))
    assert len(I) == 1, (fn, expnum, ccdname, len(I))
    Ti = T[I[0]]
    ne = (Ti.poldeg1 + 1) * (Ti.poldeg1 + 2) // 2
    Ti.psf_mask = Ti.psf_mask[:ne, :Ti.psfaxis1, :Ti.psfaxis2]
    psfex = PsfExModel(Ti=Ti)
    pix = NormalizedPixelizedPsfEx(None, psfex=psfex)
    fwhm = float(Ti.psf_fwhm)
    psf = HybridPixelizedPSF(pix, gauss=NCircularGaussianPSF([fwhm / 2.35], [1.]))
    const = psf.constantPsfAt(x, y)
    img = const.pix.img if hasattr(const, 'pix') else const.getImage(0, 0)
    img = np.asarray(img, float)
    img = img / img.sum()
    return const, img, fwhm


class Exposure:
    def __init__(self, row, psf, psf_img, fwhm):
        from .render import nominal_cd
        self.band = row['filter']
        self.sig1 = row['sig1']  # nanomaggies per pixel of this camera
        self.name = '%s-%s' % (row['expnum'], row['ccdname'])
        self.psf, self.psf_img, self.fwhm = psf, psf_img, fwhm  # fwhm in this camera's pixels
        self.cd = nominal_cd(row['cd'])
        self.pix = float(np.sqrt(abs(np.linalg.det(self.cd)))) * 3600  # arcsec / pixel
        # a DECam CCD off the 0.262" grid would get its own grid, shifting every later random draw
        # and breaking reproduction of the DECam grids; none has so far
        from .render import PIX
        assert row.get('camera', 'decam') != 'decam' or abs(self.pix - PIX) < 1e-9, (self.name, self.pix)


def load_exposures(rows, bands=('g', 'r', 'i', 'z')):
    out = []
    for r in rows:
        if r['filter'] not in bands:
            continue
        psf, img, fwhm = read_psfex(r['psfex'], r['expnum'], r['ccdname'], r['x'], r['y'])
        out.append(Exposure(r, psf, img, fwhm))
    return out


def make_wcs(N, dx=0.0, dy=0.0, cd=None, ra=150.0, dec=2.0):
    """N x N TAN grid whose pixel (N/2 + dx, N/2 + dy) (0-based) is (ra, dec); cd defaults to the target grid's."""
    from astrometry.util.util import Tan
    from .render import CD
    c = CD if cd is None else cd
    return Tan(ra, dec, N / 2 + 1 + dx, N / 2 + 1 + dy, c[0, 0], c[0, 1], c[1, 0], c[1, 1], float(N), float(N))


def make_tims(exps, images, offsets, N=None):
    """One tractor Image per exposure, each on its own camera grid (its size is the image's)."""
    from tractor import Image, ConstantFitsWcs, LinearPhotoCal, ConstantSky
    from legacypipe.bits import DQ_BITS
    tims = []
    for e, img, (dx, dy) in zip(exps, images, offsets):
        wcs = make_wcs(img.shape[0], dx, dy, e.cd)
        tim = Image(data=img.astype(np.float32), inverr=np.full(img.shape, 1 / e.sig1, np.float32),
                    wcs=ConstantFitsWcs(wcs), psf=e.psf, photocal=LinearPhotoCal(1., band=e.band),
                    sky=ConstantSky(0.), name=e.name)
        tim.band, tim.sig1, tim.subwcs = e.band, e.sig1, wcs
        tim.psf_sigma = e.fwhm / 2.35
        tim.dq = np.zeros(img.shape, np.int16)
        tim.dq_saturation_bits = DQ_BITS['satur']
        tim.imobj = ImObj(e.name, e.band, e.fwhm, e.sig1)
        tim.psfnorm = tim.galnorm = 1.0
        tims.append(tim)
    return tims


def target_mask_to_tim(mask, tim, targetwcs):
    """A boolean mask on the target grid, carried to a tim's pixels as legacypipe does
    (oneblob create_tims: resample_with_wcs, nearest pixel)."""
    from astrometry.util.resample import resample_with_wcs, OverlapError
    out = np.zeros(tim.shape, bool)
    try:
        Yo, Xo, Yi, Xi, _ = resample_with_wcs(tim.subwcs, targetwcs, intType=np.int16)
    except OverlapError:
        return out
    out[Yo, Xo] = mask[Yi, Xi]
    return out


def detect_and_fit(tims, bands, N, iblob_xy=None, all_models=False):
    """legacypipe stage_srcs + one_blob for the blob containing the stamp centre.
    Returns (source, blobmask, info dict) or (None, None, info) if nothing is detected there.
    all_models: also put the source's DCHISQ (psf, rex, dev, exp, ser) and every model one_blob fitted
    (source_summary of each) in info, for the model-selection boundary."""
    from astrometry.util.multiproc import multiproc
    from legacypipe.detection import (detection_maps, sed_matched_filters, run_sed_matched_filters,
                                      segment_and_group_sources, merge_hot_satur)
    from legacypipe.oneblob import one_blob
    from tractor import Catalog
    mp = multiproc()
    targetwcs = make_wcs(N)
    detmaps, detivs, satmaps = detection_maps(tims, targetwcs, bands, mp, apodize=10, nsatur=2)
    saturated_pix = [np.zeros((N, N), bool) for _ in bands]
    SEDs = sed_matched_filters(bands)
    e = np.array([], np.int32)
    Tnew, newcat, hot = run_sed_matched_filters(SEDs, bands, detmaps, detivs, (e, e, e), targetwcs,
                                                nsigma=6, saddle_fraction=0.1, saddle_min=2.,
                                                saturated_pix=saturated_pix, veto_map=None, mp=mp)
    info = dict(ndet=0 if Tnew is None else len(Tnew))
    if Tnew is None:
        return None, None, info
    hot = merge_hot_satur(hot, saturated_pix)
    blobmap, blobsrcs, blobslices = segment_and_group_sources(hot, Tnew)
    c = N // 2
    iblob = blobmap[c, c]
    if iblob < 0:
        # centre pixel not in a blob: take the blob of the detection nearest the centre
        d = np.hypot(Tnew.ibx - c, Tnew.iby - c)
        iblob = Tnew.blob[np.argmin(d)] if hasattr(Tnew, 'blob') else -1
        if iblob < 0:
            return None, None, info
    bslc, Isrcs = blobslices[iblob], blobsrcs[iblob]
    sy, sx = bslc
    by0, bx0 = sy.start, sx.start
    blobh, blobw = sy.stop - sy.start, sx.stop - sx.start
    blobmask = blobmap[bslc] == iblob
    cat = Catalog(*newcat)
    cat.freezeAllParams()
    timargs = []
    # each exposure's cut-out, as legacypipe.runbrick._blob_iter (including its passing 0-based
    # blob corners to the 1-based pixelxy2radec)
    rr, dd = targetwcs.pixelxy2radec([bx0, bx0, bx0 + blobw, bx0 + blobw], [by0, by0 + blobh, by0 + blobh, by0])
    for tim in tims:
        h, w = tim.shape
        _, x, y = tim.subwcs.radec2pixelxy(rr, dd)
        sx0 = int(np.clip(int(np.floor(x.min())), 0, w - 1))
        sx1 = int(np.clip(int(np.ceil(x.max())), 0, w - 1)) + 1
        sy0 = int(np.clip(int(np.floor(y.min())), 0, h - 1))
        sy1 = int(np.clip(int(np.ceil(y.max())), 0, h - 1)) + 1
        slc = (slice(sy0, sy1), slice(sx0, sx1))
        subwcsobj = tim.subwcs.get_subimage(sx0, sy0, sx1 - sx0, sy1 - sy0)
        timargs.append((tim.getImage()[slc], tim.getInvError()[slc], tim.dq[slc],
                        tim.getWcs().shifted(sx0, sy0), subwcsobj, tim.getPhotoCal(),
                        tim.getSky().shifted(sx0, sy0), tim.getPsf().getShifted(sx0, sy0),
                        tim.name, tim.band, tim.sig1, tim.imobj))
    X = (0, iblob, Isrcs, targetwcs, bx0, by0, blobw, blobh, blobmask, timargs,
         [cat[i] for i in Isrcs], bands, False, None, False, False, False,
         np.zeros((blobh, blobw), np.uint8), False, False, [])
    B = one_blob(X)
    info.update(nsrc_blob=len(Isrcs), blob_npix=int(blobmask.sum()), blob_bbox=(bx0, by0, blobw, blobh))
    if B is None or len(B) == 0:
        return None, blobmask, info
    # the source nearest the centre
    xs = np.array([targetwcs.radec2pixelxy(s.getPosition().ra, s.getPosition().dec)[1] - 1 for s in B.sources])
    ys = np.array([targetwcs.radec2pixelxy(s.getPosition().ra, s.getPosition().dec)[2] - 1 for s in B.sources])
    j = int(np.argmin(np.hypot(xs - c, ys - c)))
    info.update(nsrc_out=len(B), dcen=float(np.hypot(xs[j] - c, ys[j] - c)))
    if all_models:
        info['dchisq'] = [float(x) for x in B.dchisq[j]]
        info['models'] = {k: source_summary(m) for k, m in B.all_models[j].items()}
    full_mask = np.zeros((N, N), bool)
    full_mask[by0:by0 + blobh, bx0:bx0 + blobw] = blobmask
    return B.sources[j], full_mask, info


def source_summary(src):
    """Type, flux, r_e, e1, e2 (Tractor sky convention) and Sersic n of a fitted source."""
    from tractor.galaxy import ExpGalaxy, DevGalaxy
    from tractor.sersic import SersicGalaxy
    from legacypipe.survey import RexGalaxy
    from tractor import PointSource
    out = dict(type='NONE', re=np.nan, e1=np.nan, e2=np.nan, sersic=np.nan)
    if src is None:
        return out
    if isinstance(src, RexGalaxy):
        t = 'REX'
    elif isinstance(src, SersicGalaxy):
        t = 'SER'
    elif isinstance(src, DevGalaxy):
        t = 'DEV'
    elif isinstance(src, ExpGalaxy):
        t = 'EXP'
    elif isinstance(src, PointSource):
        t = 'PSF'
    else:
        t = type(src).__name__
    out['type'] = t
    out['flux'] = {b: float(src.getBrightness().getFlux(b)) for b in 'griz' if b in src.getBrightness().getParamNames()}
    if t in ('REX', 'EXP', 'DEV', 'SER'):
        sh = src.getShape()
        out['re'] = float(sh.re)
        if t != 'REX':
            if hasattr(sh, 'ee1'):  # EllipseESoft family: e1, e2 = e * (ee1, ee2) / |ee|
                e, ee = sh.e, np.hypot(sh.ee1, sh.ee2)
                out['e1'] = float(e * sh.ee1 / ee) if ee > 0 else 0.0
                out['e2'] = float(e * sh.ee2 / ee) if ee > 0 else 0.0
            else:  # EllipseE, as one_blob returns its final sources
                out['e1'], out['e2'] = float(sh.e1), float(sh.e2)
        else:
            out['e1'] = out['e2'] = 0.0
    if t == 'SER':
        out['sersic'] = float(src.sersicindex.getValue())
    # Tractor (e1, e2) -> the truth frame (u east, v north, angle from east toward north): e1 flips.
    # Verified on a q = 0.5 disc at position angle 0.3 rad (smoke test, 28 Nov): Tractor gave
    # (-0.275, 0.188) for a truth of 0.333 exp(0.6 i) = (0.275, 0.188).
    out['e1_tractor'], out['e2_tractor'] = out['e1'], out['e2']
    out['e1'] = -out['e1']
    return out
