"""Cell-based coadds of UNIONS r-band single exposures, for metadetection.

The recipe is DES Y6's (Yamamoto et al. 2025, arXiv:2501.05665, Sec. 3 and Appendix A), translated to MegaCam:

* The cell grid is the MegaPipe tile's own TAN pixel grid (0.1858"/px). Cells are 200 x 200 px with a 50-px
  buffer, so each owns its central 100 x 100 px (18.6"). Detections are kept only in that central region.
* An exposure CCD enters a cell only if the whole 200 x 200 footprint, plus the Lanczos taps, lies on the CCD's
  valid area shrunk by a 48-px edge buffer. So no cell contains a chip edge and the coadd PSF is continuous. A
  CCD whose footprint has more than 10% bad pixels is dropped.
* Bad pixels (flag != 0, weight 0, saturated, cosmic rays) are OR-ed with their 90-degree rotation about the cut-out
  centre, then filled by Clough-Tocher interpolation (metadetect.interpolate, as pizza-cutter does).
* Each epoch is warped onto the cell with a Lanczos-3 kernel through a local affine map fitted to its astrometric
  WCS (the residual is checked). Flux is put on a common zero point with FSCALE and conserved under the warp.
* Epochs are combined with inverse-variance weights. Each epoch's noise is the MAD of its background-subtracted
  blank sky, because the UNIONS weight maps are binary.
* A noise realisation per epoch goes through the identical interpolation, warp and sum. It gives metadetect a
  noise image with the coadd's own correlations (``use_noise_image``).
* The PSF is PSFEx (ShapePipe's smk-p3a models, the ones the v2 shapes used), drawn at the cell centre in each
  epoch, warped with the same linear map and summed with the same weights. As in DES, it is constant over the cell.
* mfrac is the weighted mean of the warped bad-pixel masks.
* Optionally (MAX_PSF_E, run_tile --max-psf-e), CCDs with a very elliptical PSF are left out. A trailed exposure
  (PSF |e| ~ 0.3) makes metacal's deconvolution amplify noise along the trail into stripes, which detection splits
  into rows of spurious, shear-dependent objects; v2 only gets noisier shapes from such an exposure.

Not done, relative to DES: no Piff, a single band, no chromatic PSF, no star or bleed-trail masks at pixel level
(objects are masked afterwards with the UNIONS DR6 healsparse ladder, as v2 is).
"""
from __future__ import annotations

import glob
import json
import tarfile
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy import ndimage

warnings.simplefilter("ignore", FITSFixedWarning)

UNIONS = Path("/project/def-mjhudson/unions-wl")
SPP = Path("/project/def-mjhudson/cdaley/sp-products")
GRAPH = SPP / "tools/tile_exposure_graph.json"

CELL, BUF, CENTRAL = 200, 50, 100
EDGE = 48
MAX_MASKED = 0.10
MAX_PSF_E = None          # skip CCDs whose PSFEx |e| (HSM, at the CCD centre) exceeds this: trailed exposures
PSF_SIZE = 51
LANCZOS_A = 3
# The UNIONS exposures are stored as int16, so saturated pixels read 32760, not the header's SATURATE = 65535.
# Until 29 Nov this was 60000 and never fired: saturated cores, bleed trails and hot columns the flag map misses went
# into the coadds unmasked and were shredded into rows of y-elongated detections (negative g1, arcminute xi excess).
SAT_RAW = 32700.0
SAT_GROW = 2              # px: saturation mask dilation, for the bleed wings
HALF_DEG = 0.25           # a tile's unique area: |xi|, |eta| < 0.25 deg about its centre
MESH = 128


@lru_cache(1)
def graph():
    return json.loads(GRAPH.read_text())["tiles"]


def tile_exposures(tile):
    return sorted(graph()[tile]["exp"])


def exposure_file(e, kind):
    return UNIONS / "exposures" / (f"{e}p" + {"image": ".fits.fz", "weight": ".weight.fits.fz",
                                             "flag": ".flag.fits.fz"}[kind])


def psf_tar(e):
    hits = glob.glob(str(SPP / "latest" / "exp" / "*" / str(e) / "psf" / f"{e}.tar"))
    return Path(hits[0]) if hits else None


def mad_sigma(x):
    return float(1.482602218505602 * np.median(np.abs(x - np.median(x))))


# ---------------------------------------------------------------------------------------------- background, CRs

def background(r, blank):
    """128-px mesh of 3-sigma-clipped medians over blank sky, 3 x 3 median-filtered, bicubic spline."""
    from scipy.interpolate import RectBivariateSpline
    ny, nx = r.shape
    my, mx = int(np.ceil(ny / MESH)), int(np.ceil(nx / MESH))
    med = np.full((my, mx), np.nan)
    for j in range(my):
        for i in range(mx):
            sl = np.s_[j * MESH:(j + 1) * MESH, i * MESH:(i + 1) * MESH]
            v = r[sl][blank[sl]]
            if v.size < 0.2 * MESH * MESH:
                continue
            m, s = np.median(v), mad_sigma(v)
            for _ in range(2):
                v = v[np.abs(v - m) < 3 * s]
                m, s = np.median(v), mad_sigma(v)
            med[j, i] = m
    if np.all(np.isnan(med)):
        return None
    if np.isnan(med).any():
        idx = ndimage.distance_transform_edt(np.isnan(med), return_distances=False, return_indices=True)
        med = med[tuple(idx)]
    med = ndimage.median_filter(med, size=3, mode="nearest")
    yc, xc = (np.arange(my) + 0.5) * MESH - 0.5, (np.arange(mx) + 0.5) * MESH - 0.5
    spl = RectBivariateSpline(yc, xc, med, kx=min(3, my - 1), ky=min(3, mx - 1))
    return spl(np.arange(ny), np.arange(nx)).astype(np.float32)


def cosmic_rays(r, sigma):
    """genshear's high-threshold sharpness detector (notes/60): r - mean of 4 neighbours > max(10 sigma, 0.5 r)."""
    nb = np.zeros_like(r)
    nb[1:-1, 1:-1] = 0.25 * (r[:-2, 1:-1] + r[2:, 1:-1] + r[1:-1, :-2] + r[1:-1, 2:])
    d = r - nb
    cr = (d > 10 * sigma) & (d > 0.5 * r)
    cr[[0, -1], :] = False
    cr[:, [0, -1]] = False
    return ndimage.binary_dilation(cr, iterations=1) if cr.any() else cr


# ------------------------------------------------------------------------------------------------------- PSFEx

def read_psfex(hdul):
    hd = hdul[1].header
    basis = np.asarray(hdul[1].data[0][0], np.float64)
    info = {k: hd.get(k, np.nan) for k in ("POLZERO1", "POLSCAL1", "POLZERO2", "POLSCAL2", "POLDEG1", "PSF_SAMP")}
    return basis, info


def eval_psfex(basis, info, x1, y1):
    """PSFEx model at a 1-based position (ShapePipe's interpsfex polynomial ordering)."""
    deg = int(info["POLDEG1"])
    xs = (x1 - info["POLZERO1"]) / info["POLSCAL1"]
    ys = (y1 - info["POLZERO2"]) / info["POLSCAL2"]
    terms = [xs ** i for i in range(deg + 1)]
    for j in range(1, deg + 1):
        terms += [xs ** i * ys ** j for i in range(deg - j + 1)]
    return np.tensordot(np.array(terms), basis[:len(terms)], axes=1)


# ------------------------------------------------------------------------------------------------------- warping

def lanczos(x, a=LANCZOS_A):
    return np.where(np.abs(x) < a, np.sinc(x) * np.sinc(x / a), 0.0)


def warp(src, xs, ys):
    """Lanczos-3 interpolation of ``src`` at source coordinates (xs = col, ys = row), kernel normalised."""
    ix, iy = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = xs - ix, ys - iy
    taps = range(-LANCZOS_A + 1, LANCZOS_A + 1)
    wx = [lanczos(fx - k) for k in taps]
    wy = [lanczos(fy - k) for k in taps]
    sx, sy = sum(wx), sum(wy)
    out = np.zeros(xs.shape, np.float64)
    for j, ky in enumerate(taps):
        row = iy + ky
        for i, kx in enumerate(taps):
            out += wy[j] * wx[i] * src[row, ix + kx]
    return out / (sx * sy)


# ---------------------------------------------------------------------------------------------------- the tile

@dataclass
class Tile:
    name: str
    wcs: WCS = field(init=False)
    shape: tuple = field(init=False)

    def __post_init__(self):
        hd = fits.getheader(UNIONS / "tiles" / f"CFIS.{self.name}.r.fits")
        self.wcs = WCS(hd)
        self.shape = (int(hd["NAXIS2"]), int(hd["NAXIS1"]))
        self.scale = abs(float(hd["CD2_2"])) * 3600.0
        self.crpix = (float(hd["CRPIX1"]) - 1.0, float(hd["CRPIX2"]) - 1.0)     # 0-based (x, y)
        half = HALF_DEG * 3600.0 / self.scale
        self.unique = (self.crpix[0] - half, self.crpix[0] + half, self.crpix[1] - half, self.crpix[1] + half)
        n = int(np.ceil(2 * half / CENTRAL))
        x0 = self.crpix[0] - n * CENTRAL / 2.0
        y0 = self.crpix[1] - n * CENTRAL / 2.0
        self.x0, self.y0 = int(np.floor(x0)), int(np.floor(y0))     # 0-based pixel of cell (0, 0)'s central corner
        self.ncell = n

    def cell_origin(self, i, j):
        """0-based tile pixel (x, y) of the first pixel of cell (i, j)'s 200 x 200 image."""
        return self.x0 + i * CENTRAL - BUF, self.y0 + j * CENTRAL - BUF

    def in_unique(self, x, y):
        u = self.unique
        return (x >= u[0]) & (x < u[1]) & (y >= u[2]) & (y < u[3])


class CCD:
    """One exposure CCD, prepared once: background-subtracted, scaled, masked, with noise level and PSFEx."""

    def __init__(self, e, ccd, ih, wh, fh, psf_member):
        hd = ih[ccd + 1].header
        self.e, self.ccd = int(e), ccd
        self.wcs = WCS(hd)
        self.fscale = float(hd["FSCALE"])
        data = np.asarray(ih[ccd + 1].data, np.float32)
        w = np.asarray(wh[ccd + 1].data, np.float32)
        flag = np.asarray(fh[ccd + 1].data)
        fin = np.isfinite(data)
        data = np.where(fin, data, 0.0)
        sat = data >= SAT_RAW
        if SAT_GROW:
            sat = ndimage.binary_dilation(sat, iterations=SAT_GROW)
        bad = (flag != 0) | (w <= 0) | sat | ~fin
        good = ~bad
        rows, cols = np.flatnonzero(good.any(1)), np.flatnonzero(good.any(0))
        self.valid = (cols[0] + EDGE, cols[-1] - EDGE, rows[0] + EDGE, rows[-1] - EDGE)   # x0, x1, y0, y1 inclusive
        v = data[good]
        m0, s0 = np.median(v), mad_sigma(v)
        obj = ndimage.binary_dilation((data - m0) > 3 * s0, iterations=3)
        bkg = background(data, good & ~obj)
        r = data - (bkg if bkg is not None else m0)
        self.sigma_raw = mad_sigma(r[good & ~obj])
        bad |= cosmic_rays(np.where(bad, 0, r), self.sigma_raw)
        r[bad] = 0.0
        self.img = r.astype(np.float32)
        self.bad = bad
        self.ny, self.nx = r.shape
        with fits.open(psf_member) as ph:
            self.psf_basis, self.psf_info = read_psfex(ph)


def load_ccds(tile: Tile, tmp: Path):
    """Every CCD of the tile's exposures that overlaps the tile image, with a PSFEx model."""
    ny, nx = tile.shape
    corners = tile.wcs.all_pix2world([0, nx - 1, 0, nx - 1, nx / 2], [0, 0, ny - 1, ny - 1, ny / 2], 0)
    ra_lo, ra_hi, de_lo, de_hi = min(corners[0]), max(corners[0]), min(corners[1]), max(corners[1])
    out, missing = [], []
    for e in tile_exposures(tile.name):
        tar = psf_tar(e)
        if tar is None or not exposure_file(e, "image").exists():
            missing.append(e)
            continue
        with tarfile.open(tar) as tf:
            names = {m.name: m for m in tf.getmembers()}
            with fits.open(exposure_file(e, "image")) as ih, fits.open(exposure_file(e, "weight")) as wh, \
                    fits.open(exposure_file(e, "flag")) as fh:
                for ccd in range(len(ih) - 1):
                    h = ih[ccd + 1].header
                    w = WCS(h)
                    nxc, nyc = int(h["ZNAXIS1"] if "ZNAXIS1" in h else h["NAXIS1"]), int(h.get("ZNAXIS2", h["NAXIS2"]))
                    c = w.all_pix2world([0, nxc - 1, 0, nxc - 1], [0, 0, nyc - 1, nyc - 1], 0)
                    if max(c[0]) < ra_lo or min(c[0]) > ra_hi or max(c[1]) < de_lo or min(c[1]) > de_hi:
                        continue
                    mname = f"star_split_ratio_80-{e}-{ccd}.psf"
                    if mname not in names:
                        continue
                    p = tmp / mname
                    if not p.exists():
                        tf.extract(names[mname], tmp)
                    if MAX_PSF_E is not None and psf_e(p) > MAX_PSF_E:
                        REJECTED_PSF.append((int(e), ccd))
                        continue
                    out.append(CCD(e, ccd, ih, wh, fh, p))
    return out, missing


REJECTED_PSF: list = []


def psf_e(path):
    """HSM |e| of a PSFEx model at its CCD's centre. Trailed exposures sit near 0.3; normal ones below 0.1."""
    import galsim
    with fits.open(path) as ph:
        basis, info = read_psfex(ph)
    p = eval_psfex(basis, info, 1024.0, 2306.0)
    m = galsim.hsm.FindAdaptiveMom(galsim.Image(p / p.sum(), scale=0.187), strict=False)
    return float(np.hypot(m.observed_shape.e1, m.observed_shape.e2))


def ccd_boxes(tile: Tile, ccds):
    """Each CCD's footprint in tile pixels (x0, x1, y0, y1), for a quick candidate test."""
    boxes = []
    for c in ccds:
        x0, x1, y0, y1 = c.valid
        ra, dec = c.wcs.all_pix2world([x0, x1, x0, x1], [y0, y0, y1, y1], 0)
        tx, ty = tile.wcs.all_world2pix(ra, dec, 0)
        boxes.append((tx.min(), tx.max(), ty.min(), ty.max()))
    return np.array(boxes)


def affine(tile: Tile, ccd: CCD, ox, oy):
    """Source (CCD) pixel = A @ (cell col, cell row) + b over the cell, fitted on a 5 x 5 grid; max residual."""
    g = np.linspace(-LANCZOS_A, CELL - 1 + LANCZOS_A, 5)
    cc, rr = np.meshgrid(g, g)
    ra, dec = tile.wcs.all_pix2world(ox + cc.ravel(), oy + rr.ravel(), 0)
    sx, sy = ccd.wcs.all_world2pix(ra, dec, 0)
    X = np.stack([cc.ravel(), rr.ravel(), np.ones(cc.size)], 1)
    cx, *_ = np.linalg.lstsq(X, sx, rcond=None)
    cy, *_ = np.linalg.lstsq(X, sy, rcond=None)
    res = np.hypot(X @ cx - sx, X @ cy - sy).max()
    A = np.array([[cx[0], cx[1]], [cy[0], cy[1]]])
    return A, np.array([cx[2], cy[2]]), res


def lsb_stat(image, noise, smooth=8.0):
    """Large-scale residual surface brightness in a cell coadd, in units of the noise smoothed the same way.

    Objects (4 sigma after 1.5-px smoothing, dilated by 4) are zeroed in both images, both are smoothed with a Gaussian of ``smooth`` px,
    and the rms and mean over the central half are divided by the smoothed noise's rms. Sky with only noise gives rms
    near 1 and mean near 0; a pupil ghost or other diffuse light the background mesh left behind gives more. It is
    measured on the unsheared coadd before metacal, so a veto on it is the same for every shear type.
    """
    s1 = ndimage.gaussian_filter(noise, 1.5).std()
    obj = ndimage.binary_dilation(ndimage.gaussian_filter(image, 1.5) > 4 * s1, iterations=4)
    a = ndimage.gaussian_filter(np.where(obj, 0.0, image), smooth)
    b = ndimage.gaussian_filter(np.where(obj, 0.0, noise), smooth)
    q = image.shape[0] // 4
    c = np.s_[q:-q, q:-q]
    sb = float(np.std(b[c]))
    return float(np.sqrt(np.mean(a[c] ** 2)) / sb), float(np.mean(a[c]) / sb)


@dataclass
class Cell:
    i: int
    j: int
    ox: int
    oy: int
    image: np.ndarray
    noise: np.ndarray
    noise2: np.ndarray | None
    mfrac: np.ndarray
    psf: np.ndarray
    sigma: float
    epochs: list
    arms: dict | None = None


def make_cell(tile: Tile, ccds, boxes, i, j, rng, nnoise=1, render=None):
    """The cell coadd; ``nnoise=2`` adds a second, independent noise realisation (for simulations).

    ``render(ccd, A, b, origin, shape)``, if given, replaces each epoch's pixels by a simulated scene drawn in that
    CCD's frame: it returns {arm: noiseless raw-unit image} on the source cut-out whose first pixel is ``origin``
    (0-based CCD x, y). Every arm gets the same fresh noise at the epoch's sigma, then the epoch's real mask,
    interpolation, warp and weight, so the coadds in ``Cell.arms`` differ only by the scene."""
    from metadetect.interpolate import interpolate_image_at_mask

    ox, oy = tile.cell_origin(i, j)
    pad = LANCZOS_A + 2
    cand = np.flatnonzero((boxes[:, 0] <= ox - pad) & (boxes[:, 1] >= ox + CELL - 1 + pad) &
                          (boxes[:, 2] <= oy - pad) & (boxes[:, 3] >= oy + CELL - 1 + pad))
    cc, rr = np.meshgrid(np.arange(CELL, dtype=float), np.arange(CELL, dtype=float))
    stack = []
    for k in cand:
        c = ccds[k]
        A, b, res = affine(tile, c, ox, oy)
        sx = A[0, 0] * cc + A[0, 1] * rr + b[0]
        sy = A[1, 0] * cc + A[1, 1] * rr + b[1]
        x0, x1, y0, y1 = c.valid
        if sx.min() - LANCZOS_A < x0 or sx.max() + LANCZOS_A > x1 or sy.min() - LANCZOS_A < y0 or \
                sy.max() + LANCZOS_A > y1:
            continue                                                     # an edge (or its buffer) in the cell
        # square source cut-out about the footprint, so the mask can be rotated by 90 degrees about its centre
        cxm, cym = 0.5 * (sx.min() + sx.max()), 0.5 * (sy.min() + sy.max())
        half = int(np.ceil(max(sx.max() - sx.min(), sy.max() - sy.min()) / 2)) + LANCZOS_A + 2
        ic, jc = int(round(cxm)), int(round(cym))
        sl = np.s_[jc - half:jc + half + 1, ic - half:ic + half + 1]
        bad = c.bad[sl]
        if bad.shape != (2 * half + 1, 2 * half + 1):
            continue
        if bad.mean() > MAX_MASKED:
            continue
        bad = bad | np.rot90(bad)
        img = c.img[sl].astype(np.float64)
        sig = c.sigma_raw
        nse = rng.normal(scale=sig, size=img.shape)
        nse2 = rng.normal(scale=sig, size=img.shape) if nnoise > 1 else None
        arms = None
        if render is not None:
            n_img = rng.normal(scale=sig, size=img.shape)
            arms = {k: v + n_img for k, v in render(c, A, b, (ic - half, jc - half), img.shape).items()}
        if bad.any():
            img = interpolate_image_at_mask(image=img, bad_msk=bad)
            nse = interpolate_image_at_mask(image=nse, bad_msk=bad)
            if nse2 is not None:
                nse2 = interpolate_image_at_mask(image=nse2, bad_msk=bad)
            if arms is not None:
                arms = {k: interpolate_image_at_mask(image=v, bad_msk=bad) for k, v in arms.items()}
                if any(v is None for v in arms.values()):
                    continue
            if img is None or nse is None:
                continue
        lx, ly = sx - (ic - half), sy - (jc - half)
        det = abs(np.linalg.det(A))
        scale = c.fscale * det
        wi = warp(img, lx, ly) * scale
        wn = warp(nse, lx, ly) * scale
        wn2 = warp(nse2, lx, ly) * scale if nse2 is not None else None
        wm = np.clip(warp(bad.astype(float), lx, ly), 0, 1)
        # PSF: PSFEx at the cell centre in this epoch, warped by the same linear map about its centre
        xc, yc = A @ np.array([CELL / 2 - 0.5, CELL / 2 - 0.5]) + b
        p = eval_psfex(c.psf_basis, c.psf_info, xc + 1.0, yc + 1.0)
        h = PSF_SIZE // 2
        pc, pr = np.meshgrid(np.arange(PSF_SIZE) - h, np.arange(PSF_SIZE) - h)
        psx = A[0, 0] * pc + A[0, 1] * pr + h
        psy = A[1, 0] * pc + A[1, 1] * pr + h
        pp = np.pad(p, LANCZOS_A + 1)
        wp = warp(pp, psx + LANCZOS_A + 1, psy + LANCZOS_A + 1)
        wp /= wp.sum()
        warms = None if arms is None else {k: warp(v, lx, ly) * scale for k, v in arms.items()}
        stack.append(dict(e=c.e, ccd=c.ccd, img=wi, arms=warms, nse=wn, nse2=wn2, msk=wm, psf=wp, var=(sig * scale) ** 2, res=res,
                          frac=float(bad.mean())))
    if not stack:
        return None
    w = np.array([1.0 / s["var"] for s in stack])
    w /= w.sum()
    image = sum(wk * s["img"] for wk, s in zip(w, stack))
    noise = sum(wk * s["nse"] for wk, s in zip(w, stack))
    noise2 = sum(wk * s["nse2"] for wk, s in zip(w, stack)) if nnoise > 1 else None
    mfrac = sum(wk * s["msk"] for wk, s in zip(w, stack))
    psf = sum(wk * s["psf"] for wk, s in zip(w, stack))
    sigma = float(np.std(noise))
    arms = None
    if render is not None:
        arms = {k: sum(wk * s["arms"][k] for wk, s in zip(w, stack)).astype(np.float32) for k in stack[0]["arms"]}
    epochs = [(s["e"], s["ccd"], float(wk), s["frac"], s["res"]) for wk, s in zip(w, stack)]
    return Cell(i, j, ox, oy, image.astype(np.float32), noise.astype(np.float32),
                None if noise2 is None else noise2.astype(np.float32), mfrac.astype(np.float32),
                psf.astype(np.float64), sigma, epochs, arms)
