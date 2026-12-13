"""A small, blended image simulation on real UNIONS cells, for the multiplicative bias of metadetection.

Each simulated cell keeps a real cell's coadd PSF and two of its noise realisations: one goes into the image, the
other is metadetect's noise image, so the noise has the real coadd's correlations and level. Onto it, galsim renders
a random scene, sheared by g1 = +0.02 and -0.02 with the same galaxies, positions and noise (the paired estimator of
Pujol et al. 2019). The whole scene is sheared, positions included, as in DES's sims. So the bias includes
detection and blending at the density given here; it does not include PSF-model error (the true PSF is the model),
chromaticity, or real morphology.

Scene, per arcmin^2, in r (coadd units have zero point 30; MegaPipe FSCALE = 10^(-0.4 (PHOTZP - 30))):
* galaxies with dN/dm proportional to 10^(0.36 m), normalised to 35 per arcmin^2 at r < 24.5, drawn over
  20 < r < 26.5, which gives about 190 per arcmin^2;
* half-light radius log-normal about 0.45" x 10^(-0.08 (r - 22)), 0.2 dex scatter, floor 0.08";
* 80% exponential discs, 20% de Vaucouleurs bulges; intrinsic ellipticity per component Gaussian with sigma 0.26,
  |e| < 0.7;
* stars: 1 per arcmin^2, 18 < r < 23, flat in magnitude.
The scene covers the 200-px cell plus 16 px, so objects straddle the cell edge as in data.
"""
from __future__ import annotations

import numpy as np

ZP = 30.0
SHEAR = 0.02
PAD = 16


def scene(rng, scale, ncell_px):
    side = (ncell_px + 2 * PAD) * scale / 60.0                      # arcmin
    area = side ** 2
    n24 = 35.0
    lo, hi, slope = 20.0, 26.5, 0.36
    ntot = n24 * (10 ** (slope * (hi - 24.5)) - 10 ** (slope * (lo - 24.5))) / (1 - 10 ** (slope * (lo - 24.5)))
    ngal = rng.poisson(ntot * area)
    u = rng.uniform(size=ngal)
    a, b = 10 ** (slope * lo), 10 ** (slope * hi)
    mag = np.log10(a + u * (b - a)) / slope
    r50 = np.maximum(0.45 * 10 ** (-0.08 * (mag - 22)) * 10 ** rng.normal(0, 0.2, ngal), 0.08)
    e = rng.normal(0, 0.26, (ngal, 2))
    while True:
        big = np.hypot(e[:, 0], e[:, 1]) > 0.7
        if not big.any():
            break
        e[big] = rng.normal(0, 0.26, (big.sum(), 2))
    bulge = rng.uniform(size=ngal) < 0.2
    nstar = rng.poisson(1.0 * area)
    smag = rng.uniform(18, 23, nstar)
    half = side * 60.0 / 2
    pos = rng.uniform(-half, half, (ngal, 2))
    spos = rng.uniform(-half, half, (nstar, 2))
    return dict(mag=mag, r50=r50, e=e, bulge=bulge, pos=pos, smag=smag, spos=spos)


def render(sc, g1, psf_img, scale, ncell_px):
    """The scene sheared by (g1, 0) about the cell centre, convolved with the PSF, on the cell's pixel grid.

    The coadd PSF image already contains the pixel, so everything is drawn with method="no_pixel"."""
    import galsim
    psf = galsim.InterpolatedImage(galsim.Image(psf_img, scale=scale), x_interpolant="lanczos15")
    shear = galsim.Shear(g1=g1, g2=0.0)
    im = galsim.ImageD(ncell_px, ncell_px, scale=scale)
    cen = im.true_center
    gsp = galsim.GSParams(maximum_fft_size=8192, folding_threshold=1e-3)
    A = shear.getMatrix()
    for k in range(len(sc["mag"])):
        flux = 10 ** (-0.4 * (sc["mag"][k] - ZP))
        if sc["bulge"][k]:
            gal = galsim.DeVaucouleurs(half_light_radius=sc["r50"][k], flux=flux, gsparams=gsp)
        else:
            gal = galsim.Exponential(half_light_radius=sc["r50"][k], flux=flux, gsparams=gsp)
        gal = gal.shear(e1=sc["e"][k, 0], e2=sc["e"][k, 1]).shear(shear)
        x, y = A @ sc["pos"][k]
        obj = galsim.Convolve(gal, psf, gsparams=gsp)
        stamp = _draw(obj, cen + galsim.PositionD(x / scale, y / scale), _box(sc["r50"][k], scale), scale)
        b = stamp.bounds & im.bounds
        if b.isDefined():
            im[b] += stamp[b]
    for k in range(len(sc["smag"])):
        flux = 10 ** (-0.4 * (sc["smag"][k] - ZP))
        x, y = A @ sc["spos"][k]
        stamp = _draw(psf * flux, cen + galsim.PositionD(x / scale, y / scale), 64, scale)
        b = stamp.bounds & im.bounds
        if b.isDefined():
            im[b] += stamp[b]
    return im.array


def _draw(obj, pos, box, scale):
    """obj drawn with its centre at image position ``pos``, on an explicitly placed box x box stamp.

    drawImage(center=pos, nx=box) put some objects one pixel off (found 30 Nov with sim_epoch's checks: an object
    at cell offset (12", -9") landed at (+1, +1) px), so the bounds and the sub-pixel offset are set by hand."""
    import galsim
    ix, iy = int(np.floor(pos.x)), int(np.floor(pos.y))
    stamp = galsim.ImageD(galsim.BoundsI(ix - box // 2, ix + box // 2 - 1, iy - box // 2, iy + box // 2 - 1), scale=scale)
    tc = stamp.true_center
    obj.drawImage(image=stamp, offset=(pos.x - tc.x, pos.y - tc.y), method="no_pixel")
    return stamp


def _box(r50, scale):
    n = int(2 * np.ceil(max(48, 14 * r50 / scale) / 2))
    return min(n, 192)
