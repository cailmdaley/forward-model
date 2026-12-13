"""Moments of real stars against a fitted PSF model, CCD by CCD.

For each star on a CCD, adaptive moments (GalSim HSM) of the star's pixels and of the PSF model
evaluated at the star's position give the model's error there: ``de1, de2`` (shear-like ellipticity,
star minus model) and ``dT/T`` with ``T = 2 sigma^2``, all in the CCD's pixel frame.
These residuals are what a ``psf_true`` must add to the model for a simulation's stars to look like
the real ones (``ResidualPsfExField``).
"""

from __future__ import annotations

import galsim
import numpy as np
from astropy.wcs import WCS

from narcissus.surveys.unions_conditions import PsfExField

STAMP = 33


def _hsm(img: np.ndarray, badpix: np.ndarray | None = None):
    im = galsim.Image(np.ascontiguousarray(img, dtype=np.float64), scale=1.0)
    bp = None if badpix is None else galsim.Image(badpix.astype(np.int32), scale=1.0)
    r = galsim.hsm.FindAdaptiveMom(im, badpix=bp, strict=False)
    if r.moments_status != 0:
        return None
    return r.observed_shape.g1, r.observed_shape.g2, 2.0 * r.moments_sigma**2, r.moments_centroid.x, r.moments_centroid.y


def measure_ccd(
    sci: np.ndarray,
    flag: np.ndarray | None,
    wcs: WCS,
    ra: np.ndarray,
    dec: np.ndarray,
    model_stamps,
    *,
    noise_rms: float,
    saturation: float = 30000.0,
    stamp: int = STAMP,
) -> dict[str, np.ndarray]:
    """Residual moments of the stars at ``(ra, dec)`` on one trimmed CCD image.

    ``sci`` is sky-subtracted; ``flag`` is nonzero on bad pixels; ``model_stamps(x1, y1)`` returns the
    PSF model's unit-sum stamps at 1-based pixel positions. Stars with a saturated or flagged pixel
    within the stamp, or whose HSM fit fails, are dropped. Returns per-star arrays including the
    1-based pixel position, the star's S/N inside the stamp and its index in the input."""
    ny, nx = sci.shape
    x0, y0 = wcs.all_world2pix(ra, dec, 0)
    h = stamp // 2
    ix, iy = np.rint(x0).astype(int), np.rint(y0).astype(int)
    ok = (ix >= h) & (ix < nx - h) & (iy >= h) & (iy < ny - h)
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        return {}
    models = model_stamps(x0[idx] + 1.0, y0[idx] + 1.0)
    rows = []
    for k, i in enumerate(idx):
        cut = sci[iy[i] - h : iy[i] + h + 1, ix[i] - h : ix[i] + h + 1]
        bad = None if flag is None else flag[iy[i] - h : iy[i] + h + 1, ix[i] - h : ix[i] + h + 1] != 0
        if cut.max() >= saturation or (bad is not None and bad[h - 3 : h + 4, h - 3 : h + 4].any()):
            continue
        s = _hsm(cut, bad)
        m = _hsm(models[k])
        if s is None or m is None:
            continue
        flux = cut.sum()
        rows.append((i, x0[i] + 1.0, y0[i] + 1.0, s[0], s[1], s[2], m[0], m[1], m[2],
                     flux / (noise_rms * stamp), cut.max()))
    if not rows:
        return {}
    a = np.array(rows)
    return dict(
        index=a[:, 0].astype(np.int64), x=a[:, 1], y=a[:, 2],
        g1_star=a[:, 3], g2_star=a[:, 4], T_star=a[:, 5], g1_model=a[:, 6], g2_model=a[:, 7], T_model=a[:, 8],
        snr=a[:, 9], peak=a[:, 10],
    )


GRID_NX, GRID_NY = 9, 19  # residual grid nodes per CCD (256-px spacing over 2048 x 4612)


def ccd_grid(nx: int = 2048, ny: int = 4612):
    """1-based pixel coordinates of the residual grid nodes of one CCD: ``(xg, yg)`` 1-D arrays."""
    return np.linspace(1.0, nx, GRID_NX), np.linspace(1.0, ny, GRID_NY)


def interp_grid(grid: np.ndarray, x1: np.ndarray, y1: np.ndarray, nx: int = 2048, ny: int = 4612) -> np.ndarray:
    """Bilinear interpolation of a ``(3, GRID_NY, GRID_NX)`` residual grid at 1-based pixels: ``(N, 3)``."""
    from scipy.ndimage import map_coordinates

    gx = (np.asarray(x1, float) - 1.0) / (nx - 1.0) * (GRID_NX - 1)
    gy = (np.asarray(y1, float) - 1.0) / (ny - 1.0) * (GRID_NY - 1)
    return np.stack([map_coordinates(g, [gy, gx], order=1, mode="nearest") for g in grid], axis=1)


def apply_moment_residual(stamp: np.ndarray, de1: float, de2: float, dt_over_t: float) -> np.ndarray:
    """A unit-sum PSF stamp sheared by ``(de1, de2)`` and dilated so its size ``T`` grows by
    ``dt_over_t``, redrawn on the same grid (the stamp already includes the pixel)."""
    im = galsim.InterpolatedImage(galsim.Image(np.ascontiguousarray(stamp, np.float64), scale=1.0),
                                  normalization="flux", x_interpolant=galsim.Lanczos(5))
    obj = im.shear(g1=float(de1), g2=float(de2)).dilate(float(np.sqrt(max(1.0 + dt_over_t, 0.1))))
    out = obj.drawImage(nx=stamp.shape[1], ny=stamp.shape[0], scale=1.0, method="no_pixel").array
    return out / out.sum()


class ResidualPsfExField(PsfExField):
    """A ``psf_true`` that is the survey's PSFEx model corrected by the error of that model measured on
    real stars: at each position the PSFEx stamp is sheared by ``(de1, de2)`` and dilated by ``dT/T``,
    interpolated from per-CCD grids (``grids[(exp_id, ccd_id)]``, shape ``(3, GRID_NY, GRID_NX)``;
    missing CCDs get no correction). Behaves as the wrapped ``PsfExField`` otherwise, so
    ``pixel.inject`` streams it the same way."""

    def __init__(self, base: PsfExField, grids: dict):
        self.__dict__.update(base.__dict__)
        self.grids = grids

    def eval_at_pixels(self, x_1based, y_1based, *, exp_id: int, ccd_id: int) -> np.ndarray:
        stamps = super().eval_at_pixels(x_1based, y_1based, exp_id=exp_id, ccd_id=ccd_id)
        g = self.grids.get((int(exp_id), int(ccd_id)))
        if g is None or len(stamps) == 0:
            return stamps
        r = interp_grid(g, x_1based, y_1based)
        return np.stack([apply_moment_residual(s, *ri) for s, ri in zip(stamps, r)])
