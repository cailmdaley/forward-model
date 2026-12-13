"""PSF handling: the target PSF Gamma and the reconvolution kernel K = Gamma/Psi.

Psi is the DFT of the PSF image on the stamp grid.  It includes the pixel response,
aliasing and the truncation of the PSF image, and it is what the data are deconvolved
by (as in metacal).  Gamma is a round Gaussian in the sky frame with variance
``gamma_scale**2`` times the PSF's major-axis adaptive-moment variance.  Note 20
sec. 1.1 and 3.1: for that choice max|K| stays at 1.0-1.2 for every PSF tried (Gamma is
much smaller than Psi wherever Psi is small), and the scale (1.1-1.5) moves only
sigma_gamma.  Gamma is chosen per epoch, not common to all epochs: the joint fit
models each epoch with its own Gamma, so a common (worst-seeing) Gamma would only add
noise to the better epochs.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from genshear.operators import Grid


def adaptive_moments(img, grid: Grid, n_iter: int = 40):
    """Adaptive second-moment matrix (pixels^2, (x, y) order) of an FFT-order image.

    The fixed point M = 2 M_w(M) of Gaussian-weighted moments with weight covariance M,
    with the centroid iterated too: the definition GalSim's HSM ``FindAdaptiveMom``
    uses (checked against it in the tests).  A fixed iteration count from a round start
    keeps it a deterministic function of the PSF image.
    """
    x, y = grid.x, grid.y
    m0 = jnp.eye(2, dtype=img.dtype) * 4.0
    c0 = jnp.zeros(2, img.dtype)

    def body(_, state):
        m, c = state
        dx, dy = x - c[0], y - c[1]
        mi = jnp.linalg.inv(m)
        w = jnp.exp(-0.5 * (mi[0, 0] * dx * dx + 2 * mi[0, 1] * dx * dy + mi[1, 1] * dy * dy)) * img
        s = jnp.sum(w)
        cn = c + jnp.stack([jnp.sum(w * dx), jnp.sum(w * dy)]) / s
        dx, dy = x - cn[0], y - cn[1]
        mxx, mxy, myy = jnp.sum(w * dx * dx) / s, jnp.sum(w * dx * dy) / s, jnp.sum(w * dy * dy) / s
        return 2.0 * jnp.array([[mxx, mxy], [mxy, myy]]), cn

    m, _ = jax.lax.fori_loop(0, n_iter, body, (m0, c0))
    return m


def gamma_variance(psf_img, jac, grid: Grid, gamma_scale: float):
    """sig2_gamma (arcsec^2) of one epoch: gamma_scale^2 x the major-axis variance of J M J^T."""
    m = adaptive_moments(psf_img, grid)
    ms = jac @ m @ jac.T
    half_tr = 0.5 * (ms[0, 0] + ms[1, 1])
    det = ms[0, 0] * ms[1, 1] - ms[0, 1] ** 2
    return gamma_scale ** 2 * (half_tr + jnp.sqrt(jnp.maximum(half_tr ** 2 - det, 0.0)))


def reconvolution_kernel(psf_img, gam):
    """K~ = Gamma~/Psi~; zero where Gamma~ has underflowed (no information is kept there)."""
    psi = jnp.fft.fft2(psf_img)
    safe = jnp.where(gam > 0, psi, 1.0)
    return jnp.where(gam > 0, gam / safe, 0.0)
