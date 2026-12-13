"""Shared pieces for the PSF-model comparison: LDAC catalogues, PSFEx models rendered as ShapePipe and
PSFEx do, and HSM moments measured as run 1's PSF validation measures them.

Ports of PSFEx 3.21.1 (astromatic/psfex src/vignet.c, sample.c), kept faithful so that a model rendered
here at a star's sub-pixel phase is the model PSFEx compared with that star while fitting:
  vignet_resample  Lanczos-3 resampling with PSFEx's per-output-pixel kernel normalisation
  recenter         PSFEx's load-time windowed recentring of a vignette (RECENTER_* constants of sample.h)
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import galsim

BIG = 1e30
INTERPW, INTERPFAC = 6, 3.0


# ---------------------------------------------------------------- catalogues
def ldac_header(path_or_hdul):
    """The image header SExtractor stored in LDAC_IMHEAD, as an astropy Header."""
    h = fits.open(path_or_hdul) if isinstance(path_or_hdul, str) else path_or_hdul
    s = h[1].data['Field Header Card'][0]
    cards = [s] if isinstance(s, str) else list(s)
    return fits.Header.fromstring(''.join(c.ljust(80) for c in cards))


def read_ldac(path):
    """(header, table) of an LDAC catalogue."""
    with fits.open(path) as h:
        return ldac_header(h), h[2].data.copy()


def fix_ldac_imhead(path):
    """Put back the spaces astropy turns to NULs when it writes LDAC_IMHEAD's 80-character header cards.
    PSFEx's header parser finds no 'END     ' card in a NUL-padded header and reads past its buffer: it
    segfaults on most files (whether one CCD survives is luck). Call after every astropy write of an LDAC
    catalogue PSFEx will read."""
    with fits.open(path) as h:
        spans = [(h.fileinfo(i)['datLoc'], x.header['NAXIS1'] * x.header['NAXIS2'])
                 for i, x in enumerate(h) if x.name == 'LDAC_IMHEAD']
    with open(path, 'r+b') as f:
        for loc, n in spans:
            f.seek(loc)
            b = f.read(n).replace(b'\x00', b' ')
            f.seek(loc)
            f.write(b)


def detsec(hdr):
    """Mosaic placement of a CCD from DETSEC: (x0, sx, y0, sy) with mosaic X = x0 + sx (x - 1)."""
    s = hdr['DETSEC'].strip('[]')
    (a, b), (c, d) = [map(int, p.split(':')) for p in s.split(',')]
    return a, (1 if b > a else -1), c, (1 if d > c else -1)


# ---------------------------------------------------------------- PSFEx resampling
def _lanczos3(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.where(np.abs(x) < 1e-5, 1.0, 0.0)
    m = (np.abs(x) >= 1e-5) & (np.abs(x) <= INTERPFAC)
    xm = x[m]
    out[m] = np.sin(np.pi * xm) * np.sin(np.pi / INTERPFAC * xm) / (np.pi * np.pi / INTERPFAC * xm * xm)
    return out


def _resample_matrix(n1, n2, d, step2, stepi):
    """1-D operator of vignet_resample along one axis: out (n2) = M @ in (n1)."""
    if stepi <= 0:
        stepi = 1.0
    dstepi = 1.0 / stepi
    m1, m2 = n1 // 2, n2 // 2
    hm = int((INTERPW / 2) / dstepi) + 2
    iw = 2 * hm
    M = np.zeros((n2, n1))
    x1 = m1 + d + (np.arange(n2) - m2) * step2
    for i in range(n2):
        if x1[i] < 0 or x1[i] > n1 - 1:          # outside the overlap: PSFEx leaves these at zero
            continue
        ix1 = int(x1[i])
        ix = np.arange(ix1 - hm, ix1 - hm + iw)
        ix = ix[(ix >= 0) & (ix < n1)]
        k = _lanczos3((ix - x1[i]) * dstepi)
        s = k.sum()
        M[i, ix] = k / s if s > 0 else k * dstepi
    return M


def vignet_resample(pix1, shape2, dx, dy, step2, stepi=1.0):
    """PSFEx vignet_resample: shift by (dx, dy) input pixels and sample at step2 input pixels per output
    pixel, image centres at (w//2, h//2)."""
    h1, w1 = pix1.shape
    h2, w2 = shape2
    Mx = _resample_matrix(w1, w2, dx, step2, stepi)
    My = _resample_matrix(h1, h2, dy, step2, stepi)
    return My @ pix1 @ Mx.T


def recenter(vig, weight, dx, dy, fluxrad):
    """PSFEx recenter_sample: windowed centroid iteration starting from (dx, dy) about the vignette centre."""
    h, w = vig.shape
    sig = fluxrad * 2.0 / 2.35
    twosig2 = 2 * sig * sig
    raper = 4 * sig
    rint2 = max(raper - 0.75, 0) ** 2
    rext2 = (raper + 0.75) ** 2
    ov = 3
    sub = (np.arange(ov) + 0.5) / ov - 0.5
    mx, my = dx + w // 2, dy + h // 2
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(16):
        ddx, ddy = xx - mx, yy - my
        r2 = ddx * ddx + ddy * ddy
        area = (r2 < rext2).astype(float)
        ann = (r2 > rint2) & (r2 < rext2)
        if ann.any():                                  # oversampled annulus
            sx = ddx[ann][:, None, None] + sub[None, None, :]
            sy = ddy[ann][:, None, None] + sub[None, :, None]
            area[ann] = ((sx * sx + sy * sy) < raper * raper).mean(axis=(1, 2))
        area *= np.exp(-r2 / twosig2)
        pix = np.where(weight > 0, vig, 0.0)
        bad = (weight <= 0) & (area > 0)
        if bad.any():                                  # PSFEx substitutes the symmetric pixel
            x2 = (mx * 2 + 0.49999 - xx[bad]).astype(int)
            y2 = (my * 2 + 0.49999 - yy[bad]).astype(int)
            ok = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
            v = np.zeros(bad.sum())
            v[ok] = np.where(weight[y2[ok], x2[ok]] > 0, vig[y2[ok], x2[ok]], 0.0)
            pix[bad] = v
        lp = area * pix
        tv = lp.sum()
        if tv <= 0:
            break
        sx_, sy_ = (lp * ddx).sum() / tv, (lp * ddy).sum() / tv
        mx += 2.0 * sx_
        my += 2.0 * sy_
        if sx_ * sx_ + sy_ * sy_ < 1e-6:
            break
    return mx - w // 2, my - h // 2


def psfex_weights(vig, backnoise, gain, prof_accuracy=0.01):
    """PSFEx make_weights: 1/variance per pixel, zero where SExtractor masked the vignette."""
    noise2 = backnoise ** 2 + (prof_accuracy * vig) ** 2 + np.where((vig > 0) & (gain > 0), vig / gain, 0)
    return np.where(vig <= -BIG, 0.0, 1.0 / noise2)


def star_offset(row, hdr, center=('XWIN_IMAGE', 'YWIN_IMAGE')):
    """The star's sub-pixel offset from the vignette centre, as PSFEx loads it (recentred)."""
    x, y = float(row[center[0]]), float(row[center[1]])
    dx, dy = x - int(x + 0.49999), y - int(y + 0.49999)
    vig = np.asarray(row['VIGNET'], dtype=np.float64)
    wt = psfex_weights(vig, hdr['SEXBKDEV'], hdr['SEXGAIN'])
    return recenter(np.where(vig <= -BIG, 0, vig), wt, dx, dy, float(row['FLUX_RADIUS']))


# ---------------------------------------------------------------- PSFEx models
class PSFExModel:
    """A PSFEx .psf model. comp: (ncoeff, ny, nx); polynomial over the context keys with PSFEx's term
    order (that of ShapePipe's interpsfex for two keys in one group)."""

    def __init__(self, path):
        with fits.open(path) as h:
            hd = h[1].header
            self.comp = np.array(h[1].data['PSF_MASK'][0], dtype=np.float64)
            self.hdr = hd
        self.samp = hd['PSF_SAMP']
        self.deg = hd.get('POLDEG1', 0)
        self.zero = [hd.get('POLZERO1', 0.), hd.get('POLZERO2', 0.)]
        self.scal = [hd.get('POLSCAL1', 1.), hd.get('POLSCAL2', 1.)]
        self.accepted = hd.get('ACCEPTED', 0)
        self.chi2 = hd.get('CHI2', 0.)

    def terms(self, x, y):
        xs, ys = (x - self.zero[0]) / self.scal[0], (y - self.zero[1]) / self.scal[1]
        t = [xs ** i for i in range(self.deg + 1)]
        for j in range(1, self.deg + 1):
            t += [xs ** i * ys ** j for i in range(self.deg - j + 1)]
        return np.array(t)

    def loc(self, x, y):
        """Model on its own grid at context (x, y): ShapePipe's interpsfex."""
        return np.tensordot(self.terms(x, y), self.comp, axes=1)

    def render(self, x, y, dx=0.0, dy=0.0, size=51, native=False):
        """Model on image pixels with the star at (dx, dy) from the stamp centre. native=True returns the
        model grid itself, as run-1 ShapePipe does (centred, sampling ignored)."""
        L = self.loc(x, y)
        if native:
            return L
        vs = 1.0 / self.samp
        return vignet_resample(L, (size, size), -dx * vs, -dy * vs, vs, 1.0)


# ---------------------------------------------------------------- HSM as run 1's validation
def local_jac(hdr):
    w = galsim.AstropyWCS(wcs=WCS(hdr))
    return lambda x, y: w.local(image_pos=galsim.PositionD(float(x), float(y)))


def hsm(img, jac, mask=None):
    """(g1, g2, T = 2 sigma^2 [arcsec^2], flag) in sky coordinates, as ShapePipe's validation."""
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), wcs=jac)
    kw = dict(strict=False, use_sky_coords=True)
    if mask is not None:
        kw['badpix'] = galsim.Image(mask.astype(np.int32), wcs=jac)
    m = galsim.hsm.FindAdaptiveMom(im, **kw)
    bad = int(bool(m.error_message))
    return m.observed_shape.g1, m.observed_shape.g2, 2 * m.moments_sigma ** 2, bad


# ---------------------------------------------------------------- static sub-CCD term
CELLS = (13, 6)          # (ny, nx) cells per CCD; the static pattern in run 1's residuals saturates here (~1.1')
CROP = 10                # residual maps keep the central 31 x 31 pixels of the 51 x 51 stamp


def cell_weights(x, y, naxis1, naxis2, cells=CELLS):
    """Bilinear weights of a CCD position over the cell centres: [(iy, ix, w)], clamped at the CCD edges.
    The same weights scatter training-star residuals into cells and gather the term at a reserve star."""
    ny, nx = cells
    u = np.clip(x / (naxis1 / nx) - 0.5, 0, nx - 1)
    v = np.clip(y / (naxis2 / ny) - 0.5, 0, ny - 1)
    i0, j0 = min(int(u), nx - 2), min(int(v), ny - 2)
    fu, fv = u - i0, v - j0
    return [(j0, i0, (1 - fu) * (1 - fv)), (j0, i0 + 1, fu * (1 - fv)),
            (j0 + 1, i0, (1 - fu) * fv), (j0 + 1, i0 + 1, fu * fv)]
