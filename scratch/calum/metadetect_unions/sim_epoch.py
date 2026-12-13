"""The paired image simulation drawn epoch by epoch, so the measured PSF is a model, as in the data.

sim.py draws the scene once, convolved with the cell's coadd PSF, which is also the PSF metadetect is given: the PSF
is exact. Here each simulated galaxy is drawn into every exposure-CCD that enters the cell, in that CCD's pixel frame
(the cell's local affine WCS), convolved with that CCD's PSFEx model evaluated at the galaxy's own position. Each epoch
then gets fresh noise at its measured sigma and goes through the real cell pipeline: its real bad-pixel mask with
90-degree symmetrisation and interpolation, the Lanczos-3 warp, inverse-variance weights (cellcoadd.make_cell's render
hook). Metadetect is given the same coadd PSF as for data: PSFEx at the cell centre, warped and summed.

So the bias includes what sim.py's does (detection, blending, the paired +-0.02 shear of the whole scene) and also
* the coadd PSF being a weighted sum taken at the cell centre, while the scene's PSF varies over the cell and between
  epochs, and is modified by each epoch's masking and interpolation;
* optionally (``psf_err``), PSFEx-model error: each exposure-CCD's rendering PSF is dilated by 1 + ds and sheared by
  (de1, de2), drawn once per exposure-CCD (so it is coherent across the cells of a tile, like a real model error),
  while metadetect is given the unperturbed model. The default widths, sigma(e) = 0.0025 per component and
  sigma(ds) = 0.005, are of the order of the per-CCD star - PSFEx residuals measured on these data (stripe_starres.py:
  median |<de>| 0.003 over 118k exposure-CCDs);
* optionally (``trails``), satellite trails: a straight Gaussian line across one exposure of the tile, unsheared and
  the same in both arms, so the trail veto (trails.py) acts on the simulation as on the data.

Still not included: real galaxy morphology, chromatic PSFs, stars and ghosts at their real positions, the DR6 masks.
"""
from __future__ import annotations

import numpy as np

import cellcoadd as cc
import sim

TRAIL_SIGMA_PX = 1.7          # Gaussian width across a trail, CCD px (FWHM 0.75")


def ccd_perturbation(e, ccd, seed, sig_e, sig_s):
    r = np.random.RandomState((int(e) * 41 + int(ccd) * 7 + seed * 1_000_003) % 2 ** 31)
    return r.normal(0, sig_e), r.normal(0, sig_e), r.normal(0, sig_s)


def draw_trails(rng, tile, ccds, frac, peak_range=(2.0, 30.0)):
    """With probability ``frac``, one trail on this tile: (exposure, point and angle in tile px, peak in sigma)."""
    if rng.uniform() >= frac:
        return []
    exps = sorted({c.e for c in ccds})
    e = exps[rng.randint(len(exps))]
    ny, nx = tile.shape
    lo, hi = np.log(peak_range[0]), np.log(peak_range[1])
    return [dict(exp=int(e), x=rng.uniform(0.25, 0.75) * nx, y=rng.uniform(0.25, 0.75) * ny,
                 ang=rng.uniform(0, np.pi), peak=float(np.exp(rng.uniform(lo, hi))))]


def make_render(scene, ox, oy, scale, trails=(), psf_err=None, seed=1):
    """A render(ccd, A, b, origin, shape) for cellcoadd.make_cell: {"p": image, "m": image} in raw CCD units."""
    import galsim
    gsp = galsim.GSParams(maximum_fft_size=8192, folding_threshold=1e-3)
    c0 = (cc.CELL - 1) / 2.0
    shears = {"p": galsim.Shear(g1=sim.SHEAR, g2=0.0), "m": galsim.Shear(g1=-sim.SHEAR, g2=0.0)}
    objs = [("gal", k) for k in range(len(scene["mag"]))] + [("star", k) for k in range(len(scene["smag"]))]

    def render(c, A, b, origin, shape):
        Ainv = np.linalg.inv(A)
        J = scale * Ainv                                 # CCD px -> cell-frame arcsec (u along cell x)
        wcs = galsim.JacobianWCS(J[0, 0], J[0, 1], J[1, 0], J[1, 1])
        ny, nx = shape
        bounds = galsim.BoundsI(origin[0] + 1, origin[0] + nx, origin[1] + 1, origin[1] + ny)
        ims = {k: galsim.ImageD(bounds, wcs=wcs) for k in shears}
        pert = None if psf_err is None else ccd_perturbation(c.e, c.ccd, seed, *psf_err)
        for kind, k in objs:
            pos = scene["pos"][k] if kind == "gal" else scene["spos"][k]
            # the PSF where the light lands (unsheared position; the shear moves it < 0.4", far below PSFEx's scale)
            x0, y0 = A @ (c0 + pos / scale) + b
            if not (-40 <= x0 - origin[0] <= nx + 40 and -40 <= y0 - origin[1] <= ny + 40):
                continue
            p = cc.eval_psfex(c.psf_basis, c.psf_info, x0 + 1.0, y0 + 1.0)
            p = p / p.sum()
            psf = galsim.InterpolatedImage(galsim.Image(p, wcs=wcs), x_interpolant="lanczos15", gsparams=gsp)
            if pert is not None:
                psf = psf.dilate(1.0 + pert[2]).shear(g1=pert[0], g2=pert[1])
            if kind == "gal":
                flux = 10 ** (-0.4 * (scene["mag"][k] - sim.ZP)) / c.fscale
                prof = galsim.DeVaucouleurs if scene["bulge"][k] else galsim.Exponential
                gal = prof(half_light_radius=scene["r50"][k], flux=flux, gsparams=gsp)
                gal = gal.shear(e1=scene["e"][k, 0], e2=scene["e"][k, 1])
                box = sim._box(scene["r50"][k], scale)
            else:
                flux = 10 ** (-0.4 * (scene["smag"][k] - sim.ZP)) / c.fscale
                box = 64
            for arm, sh in shears.items():
                obj = galsim.Convolve(gal.shear(sh), psf, gsparams=gsp) if kind == "gal" else psf * flux
                x, y = sh.getMatrix() @ pos
                xs, ys = A @ (c0 + np.array([x, y]) / scale) + b
                # explicit bounds and offset: drawImage(center=...) put 2 of 4 epochs one pixel off with this wcs
                ix, iy = int(np.floor(xs + 1.0)), int(np.floor(ys + 1.0))
                stamp = galsim.ImageD(galsim.BoundsI(ix - box // 2, ix + box // 2 - 1, iy - box // 2, iy + box // 2 - 1),
                                      wcs=wcs)
                tc = stamp.true_center
                obj.drawImage(image=stamp, offset=(xs + 1.0 - tc.x, ys + 1.0 - tc.y), method="no_pixel")
                bb = stamp.bounds & bounds
                if bb.isDefined():
                    ims[arm][bb] += stamp[bb]
        out = {k: v.array.copy() for k, v in ims.items()}
        for t in trails:
            if t["exp"] != c.e:
                continue
            yy, xx = np.mgrid[origin[1]:origin[1] + ny, origin[0]:origin[0] + nx].astype(float)
            cx = Ainv[0, 0] * (xx - b[0]) + Ainv[0, 1] * (yy - b[1]) + ox - t["x"]     # tile px
            cy = Ainv[1, 0] * (xx - b[0]) + Ainv[1, 1] * (yy - b[1]) + oy - t["y"]
            d = (-np.sin(t["ang"]) * cx + np.cos(t["ang"]) * cy) * np.sqrt(abs(np.linalg.det(Ainv)))  # ~CCD px
            line = t["peak"] * c.sigma_raw * np.exp(-0.5 * (d / TRAIL_SIGMA_PX) ** 2)
            for k in out:
                out[k] += line
        return out

    return render
