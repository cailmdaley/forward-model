"""Smooth selection on each object's own measured S/N and size, calibrated by Stein.

The estimator measures, on its own image, a signal-to-noise ``snr`` and a size ratio
``T/T_psf``, and returns the weighted ellipticity h = w e with

    w = W(ln snr; ln snr_lo, ln snr_hi) * W(ln T/T_psf; ln size_lo, ln size_hi),
    W(x; a, b) = sigmoid((x - a)/delta) * sigmoid((b - x)/delta).

w is a smooth (C-infinity) function of the pixels, so Stein's response of the product,
R^[w e] = grad(w e) . L X - Tr(L Sigma H_{w e}), is exactly dE[w e]/dg: the selection
response is the part of the gradient and Hessian that comes from w (notes/40 sec. 1.1).
A hard cut is not calibrated this way (its Hessian has a surface delta); the default width
delta = 0.075 in ln S/N and ln size selects essentially the hard cut's galaxies (notes/40:
any delta >= 0.025 is calibrated, the response scatter grows slowly as delta shrinks, the
optimum is 0.05-0.1).

Both selection quantities are 90-degree symmetric functions of the image (measured on the
round-Gamma view with the 90-degree-symmetrised noise spectrum and weight), otherwise the
selection correlates with the PSF direction and c != 0 (notes/40 sec. 1.1).

Defaults mirror ShapePipe / sp_validation: 10 < S/N < 500 and 0.707 < T/T_psf < 3.
The definitions are this package's, not ngmix's:

* GaussFit: S/N = F A/sqrt(B), the S/N of the flux of the fitted shape under the fit's own
  weight (A = <m, W m>, B = <m, W Sigma W m> for the unit-flux model m); T = trace of the
  fitted pre-PSF covariance; T_psf = trace of the PSF's adaptive second moments (sky frame),
  averaged over epochs.
* Moments: S/N = F_w/sd(F_w) of a Gaussian-weighted flux (the moments' weight, epochs
  combined by inverse variance); size from rho = <r^2>_w = B_w/F_w, cut at the rho that a
  round Gaussian of T/T_psf = size_lo, size_hi would give through the same weights, with the
  sigmoid width mapped so that it is delta in ln T locally.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class Selection:
    snr: tuple[float, float] = (10.0, 500.0)      # S/N window
    size: tuple[float, float] = (0.707, 3.0)      # T / T_psf window
    delta: float = 0.075                          # sigmoid width in ln S/N and ln T


def window(x, lo, hi, d_lo, d_hi=None):
    """sigmoid((x - lo)/d_lo) sigmoid((hi - x)/d_hi): a smooth top hat in x (log quantities)."""
    d_hi = d_lo if d_hi is None else d_hi
    return jax.nn.sigmoid((x - lo) / d_lo) * jax.nn.sigmoid((hi - x) / d_hi)


def weight(ln_snr, ln_size, sel: Selection, ln_size_lo=None, ln_size_hi=None, d_lo=None, d_hi=None):
    """w from ln S/N and a log-size variable; the size window defaults to ln(T/T_psf) bounds."""
    lo = np.log(sel.size[0]) if ln_size_lo is None else ln_size_lo
    hi = np.log(sel.size[1]) if ln_size_hi is None else ln_size_hi
    d_lo = sel.delta if d_lo is None else d_lo
    d_hi = sel.delta if d_hi is None else d_hi
    return window(ln_snr, np.log(sel.snr[0]), np.log(sel.snr[1]), sel.delta) * window(ln_size, lo, hi, d_lo, d_hi)


def gauss_ln_snr_taylor(u, weight_k, spectrum, geo, profile_k):
    """Value, gradient and Hessian in u of q(u) = ln A - 1/2 ln B, so that
    ln S/N = u_0 + q(u) for the Gaussian fit (u_0 = ln F).  Pixel sums at u (full plane)."""
    def q(uu):
        unit = uu.at[0].set(0.0).at[4].set(0.0).at[5].set(0.0)
        m = profile_k(unit, geo.ku, geo.kv) * geo.gam
        m2 = m.real ** 2 + m.imag ** 2                  # not |m|^2: abs has no second derivative at 0
        a = jnp.sum(weight_k * m2)
        b = jnp.sum(weight_k * weight_k * spectrum * m2)
        return jnp.log(a) - 0.5 * jnp.log(b) - 0.5 * jnp.log(float(np.prod(spectrum.shape[-2:])))
    return q(u), jax.grad(q)(u), jax.hessian(q)(u)


def psf_trace(psf_moments_pix, jac):
    """T_psf (arcsec^2), the epoch mean of tr(J M J^T) for adaptive moments M (pixels^2)."""
    ms = jnp.einsum("eab,ebc,edc->ead", jac, psf_moments_pix, jac)
    return jnp.mean(ms[:, 0, 0] + ms[:, 1, 1])


def moments_size_thresholds(sel: Selection, t_psf, sig2_gamma, sig2_w, beta):
    """(ln rho_lo, ln rho_hi, delta_lo, delta_hi) for the moments' size window.

    For a round Gaussian of pre-PSF T, the epoch-e image (after Gamma_e) has variance
    s2_e = T/2 + sig2_gamma_e per axis; under the weight of variance sig2_w,e its weighted
    flux is F_e = sig2_w/(sig2_w + s2_e) and its weighted <r^2> is 2 s2_e sig2_w/(s2_e + sig2_w).
    rho(T) = sum beta_e F_e <r^2>_e / sum beta_e F_e: the same combination as the data.
    Data-independent (PSFs and noise only), so the thresholds carry no Stein term."""
    def ln_rho(ln_t):
        s2 = 0.5 * jnp.exp(ln_t) + sig2_gamma
        f = sig2_w / (sig2_w + s2)
        r2 = 2 * s2 * sig2_w / (s2 + sig2_w)
        return jnp.log(jnp.sum(beta * f * r2) / jnp.sum(beta * f))
    out = []
    for ratio in sel.size:
        lt = jnp.log(ratio * t_psf)
        out.append((ln_rho(lt), sel.delta * jax.grad(ln_rho)(lt)))
    return out[0][0], out[1][0], out[0][1], out[1][1]
