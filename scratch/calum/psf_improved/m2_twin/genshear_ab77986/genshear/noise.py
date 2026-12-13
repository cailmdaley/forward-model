"""Noise of the reconvolved image X: its covariance, the symmetrising noise, the Price term.

Spectra are in pixel-variance units: a stationary covariance with spectrum S acts as
Sigma v = IFFT(S FFT(v)), so white noise of standard deviation sigma has S = sigma^2.
All covariance operators here take and return Fourier arrays (E, N, N).

Additive bias (note 20 sec. 1.3).  If the population is isotropic, Gamma round, the
estimator 90-degree equivariant and the noise of X 90-degree symmetric, then c = 0
exactly.  Adding noise with spectrum S_add(k) = max(S_X(R90 k) - S_X(k), 0) makes the
total max(S_X(k), S_X(R90 k)) symmetric.  It costs 8-14% of the noise variance, against
100% for metacal's rotated fixnoise, and Stein stays exact with Sigma_X + Sigma_add.
The rotation is done on the pixel grid; it is the sky's 90-degree rotation when J is
conformal (a rotation, scale and possibly a flip), which holds for CFHT/MegaCam to the
level of the camera distortion.

Price term (note 20 sec. 1.4).  With signal-dependent noise Var_i = sigma^2 + mu_i/gain
the covariance depends on g, and dE[e]/dg gains 1/2 Tr(K Sigma' K^H H_e) with
Sigma' = diag(d mu/dg)/gain.  mu and d mu/dg are not observable; they are taken from the
fitted model rendered with the epoch's PSF (a plug-in: Phase 2 validated the term with
the true mu, and its plug-in from the data cost about 1e-3 in m at alpha mu_peak 0.5).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from genshear.operators import rot90_fft


def symmetrising_spectrum(s_x):
    """S_add = max(S_X o R90 - S_X, 0), per epoch (E, N, N)."""
    return jnp.maximum(rot90_fft(s_x) - s_x, 0.0)


def draw_stationary(key, spectrum):
    """A real Gaussian field with the given spectrum, returned as its Fourier transform."""
    z = jax.random.normal(key, spectrum.shape, jnp.float32).astype(spectrum.dtype)     # dtype-independent draw
    return jnp.sqrt(spectrum) * jnp.fft.fft2(z)


def stationary_op(spectrum):
    return lambda vk: spectrum * vk


def diagonal_op(kern, var):
    """K diag(var) K^H in Fourier form, for a per-pixel variance map var (E, N, N)."""
    return lambda vk: kern * jnp.fft.fft2(var * jnp.fft.ifft2(jnp.conj(kern) * vk).real)


def poisson_op(kern, sigma, mu, gain, s_add):
    """Covariance of X with sky plus source noise: K diag(sigma^2 + mu/gain) K^H + Sigma_add."""
    var = sigma[:, None, None] ** 2 + jnp.maximum(mu, 0.0) / gain
    dop = diagonal_op(kern, var)
    return lambda vk: dop(vk) + s_add * vk
