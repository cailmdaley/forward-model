"""Differentiable CMB lensing Gaussian-tail synthesis and observation model.

Pure JAX functions with explicit harmonic latents or explicit PRNG keys (never
hidden RNG), composable under `jax.jit`, `jax.grad`, and `jax.vmap`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from . import sht


def white_noise_latents(
    key: jax.Array,
    lmax: int,
    shape: tuple[int, ...] = (),
    *,
    dtype=jnp.float64,
) -> jax.Array:
    """Draw standard-normal isometric real harmonic latents of shape `(*shape, (lmax + 1)^2)`."""
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    return jax.random.normal(key, shape + (n_real,), dtype=dtype)


def _resolve_latents(
    latents: jax.Array | None,
    key: jax.Array | None,
    lmax: int,
    dtype,
) -> jax.Array:
    if (latents is None) == (key is None):
        raise ValueError("Provide exactly one of 'latents' or 'key'")
    if latents is not None:
        return jnp.asarray(latents, dtype=dtype)
    return white_noise_latents(key, lmax, dtype=dtype)


def _infer_lmax_from_real_latents(latents: jax.Array) -> int:
    n_real = latents.shape[-1]
    root = math.isqrt(n_real)
    if root * root != n_real or root < 1:
        raise ValueError(f"Real harmonic latent length {n_real} must equal (lmax + 1)^2")
    return root - 1


def gaussian_alm(
    cl: jax.Array,
    *,
    latents: jax.Array | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    dtype=None,
) -> jax.Array:
    """Synthesize isotropic complex HEALPix `alm` with power spectrum `cl`.

    Uses explicit real white-noise `latents` (shape `(..., (lmax + 1)^2)`) or an
    explicit JAX PRNG `key`. Differentiable with respect to both `cl` and `latents`,
    with finite zero gradient where `cl <= 0`.
    """
    cl = jnp.asarray(cl)
    if lmax is None:
        lmax = _infer_lmax_from_real_latents(latents) if latents is not None else (cl.shape[0] - 1)
    if dtype is not None:
        rdtype = sht._real_dtype(dtype)
    elif latents is not None:
        rdtype = sht._real_dtype(jnp.asarray(latents).dtype)
    else:
        rdtype = cl.dtype
    z = _resolve_latents(latents, key, lmax, rdtype)
    cl_use = cl[: lmax + 1].astype(rdtype)
    if cl_use.shape[0] <= lmax:
        cl_use = jnp.pad(cl_use, (0, lmax + 1 - cl_use.shape[0]))
    pos = cl_use > 0.0
    sqrt_cl = jnp.where(pos, jnp.sqrt(jnp.where(pos, cl_use, jnp.asarray(1.0, dtype=rdtype))), 0.0)
    u = sht.real_to_complex_alm(z, lmax)
    return sht.almxfl(u, sqrt_cl, lmax=lmax)


def gaussian_map(
    cl: jax.Array,
    nside: int,
    *,
    latents: jax.Array | None = None,
    key: jax.Array | None = None,
    lmax: int | None = None,
    dtype=None,
    nthreads: int = 1,
) -> jax.Array:
    """Synthesize a real HEALPix RING map `(npix,)` from isotropic spectrum `cl`."""
    cl = jnp.asarray(cl)
    if lmax is None:
        lmax = _infer_lmax_from_real_latents(latents) if latents is not None else (cl.shape[0] - 1)
    alm = gaussian_alm(cl, latents=latents, key=key, lmax=lmax, dtype=dtype)
    return sht.alm2map(alm, nside, lmax=lmax, spin=0, nthreads=nthreads)


def tail_power_spectrum(
    cl_full: jax.Array,
    cls_shells: jax.Array,
    w_cmb: jax.Array,
    *,
    ncorr: int | None = None,
    ncorr_full_below_ell: int = 0,
) -> jax.Array:
    """Compute exact power-matched residual `z > z_max` tail spectrum `max(0, C_full - w^T C_shells w)`.

    When `ncorr` is given, only shell pairs retained by banded correlation
    (`|i - j| <= ncorr`, plus all pairs for `ell < ncorr_full_below_ell`) contribute
    to the shell convergence spectrum so `C_shells + C_tail == C_full` wherever
    `C_shells <= C_full`.
    """
    cl_full = jnp.asarray(cl_full)
    cls_shells = jnp.asarray(cls_shells, dtype=cl_full.dtype)
    w_cmb = jnp.asarray(w_cmb, dtype=cl_full.dtype)
    nl = min(cl_full.shape[0], cls_shells.shape[-1])
    cls_eff = cls_shells[:, :, :nl]
    if ncorr is not None:
        n_shells = cls_eff.shape[0]
        idx = np.arange(n_shells)
        in_band = np.abs(idx[:, None] - idx[None, :]) <= int(ncorr)
        ell_mask = np.arange(nl) < int(ncorr_full_below_ell)
        keep = jnp.asarray(in_band[:, :, None] | ell_mask[None, None, :])
        cls_eff = jnp.where(keep, cls_eff, jnp.asarray(0.0, dtype=cl_full.dtype))
    cl_shells = jnp.einsum("i,j,ijl->l", w_cmb, w_cmb, cls_eff)
    return jnp.maximum(cl_full[:nl] - cl_shells, 0.0)


def observe_cmb(
    kappa_cmb: jax.Array,
    *,
    nside: int | None = None,
    lmax: int | None = None,
    response_ell: jax.Array | None = None,
    filter_ell: jax.Array | None = None,
    mask: jax.Array | None = None,
    noise_cl: jax.Array | None = None,
    noise_latents: jax.Array | None = None,
    key: jax.Array | None = None,
    noise_mask: jax.Array | None = None,
    input_is_alm: bool = False,
    niter: int = 3,
    weights: jax.Array | None = None,
    nthreads: int = 1,
) -> jax.Array:
    """Apply CMB lensing observation model: harmonic response, filter, mask, and reconstruction noise.

    Models the observed convergence map as:
      - When `noise_mask is None` (shared spatial mask):
            kappa_obs = mask * alm2map(F_l * (R_l * kappa_lm + n_lm))
        so on the full sky the auto-spectrum is `F_l^2 * (R_l^2 * C_l + N_l)` and
        cross-spectra with any LSS tracer `X` are `F_l * R_l * C_l^{kappa X}`.
      - When `noise_mask is not None` (separate spatial envelopes for signal and noise,
        such as SPT-3G `S * B^6` signal vs `S * B^4.69` noise or inhomogeneous local RMS):
            kappa_obs = mask * alm2map(F_l * R_l * kappa_lm)
                        + noise_mask * alm2map(F_l * n_lm)

    Parameters
    ----------
    kappa_cmb
        True CMB convergence HEALPix RING map `(npix,)` (default) or complex `alm`
        `(nalm,)` when `input_is_alm=True`.
    nside
        Output HEALPix resolution (inferred from `kappa_cmb` map when `input_is_alm=False`).
    lmax
        Maximum multipole for harmonic operations and noise synthesis.
    response_ell
        Optional harmonic signal response `R_l` multiplying the signal `kappa_lm` only.
    filter_ell
        Optional harmonic analysis filter `F_l` multiplying both signal and noise.
    mask
        Optional pixel-space mask `(npix,)` applied to the signal (and noise if `noise_mask is None`).
    noise_cl
        Optional reconstruction noise power spectrum `N_l`. Requires exactly one of
        `noise_latents` or `key`.
    noise_latents, key
        Explicit real harmonic white-noise latents or JAX PRNG key for the noise realization.
    noise_mask
        Optional separate pixel-space mask / RMS envelope `(npix,)` applied to the noise map.
    input_is_alm
        Set `True` when `kappa_cmb` is already in complex HEALPix `alm` form.
    niter, weights
        Richardson iteration count and quadrature weights for `sht.map2alm` when `kappa_cmb`
        is a map and harmonic filtering/response is requested.
    nthreads
        Number of threads passed to `ducc0`.

    Returns
    -------
    kappa_obs
        Observed CMB convergence HEALPix RING map of shape `(npix,)`.
    """
    kappa_cmb = jnp.asarray(kappa_cmb)
    if input_is_alm:
        if nside is None:
            raise ValueError("nside must be specified when input_is_alm=True")
        if lmax is None:
            lmax = sht.alm_size_to_lmax(kappa_cmb.shape[-1])
    else:
        nside_map = sht.npix2nside(kappa_cmb.shape[-1])
        if nside is None:
            nside = nside_map
        elif nside != nside_map:
            raise ValueError(f"nside={nside} does not match map nside={nside_map}")
        if lmax is None:
            if noise_latents is not None:
                lmax = _infer_lmax_from_real_latents(noise_latents)
            else:
                lmax = 3 * nside - 1

    noise_alm = None
    if noise_cl is not None:
        noise_alm = gaussian_alm(noise_cl, latents=noise_latents, key=key, lmax=lmax)

    has_harmonic_op = input_is_alm or (response_ell is not None) or (filter_ell is not None)

    if noise_mask is None:
        if has_harmonic_op:
            sig_alm = (
                kappa_cmb
                if input_is_alm
                else sht.map2alm(
                    kappa_cmb, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads
                )
            )
            if response_ell is not None:
                sig_alm = sht.almxfl(sig_alm, response_ell, lmax=lmax)
            total_alm = sig_alm if noise_alm is None else (sig_alm + noise_alm)
            if filter_ell is not None:
                total_alm = sht.almxfl(total_alm, filter_ell, lmax=lmax)
            out = sht.alm2map(total_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
        else:
            out = (
                kappa_cmb
                if noise_alm is None
                else (kappa_cmb + sht.alm2map(noise_alm, nside, lmax=lmax, spin=0, nthreads=nthreads))
            )
        if mask is not None:
            out = out * jnp.asarray(mask, dtype=out.dtype)
        return out

    # Separate spatial envelopes for signal and noise
    if has_harmonic_op:
        sig_alm = (
            kappa_cmb
            if input_is_alm
            else sht.map2alm(
                kappa_cmb, lmax, spin=0, niter=niter, weights=weights, nthreads=nthreads
            )
        )
        if response_ell is not None:
            sig_alm = sht.almxfl(sig_alm, response_ell, lmax=lmax)
        if filter_ell is not None:
            sig_alm = sht.almxfl(sig_alm, filter_ell, lmax=lmax)
        sig_map = sht.alm2map(sig_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
    else:
        sig_map = kappa_cmb

    if mask is not None:
        sig_map = sig_map * jnp.asarray(mask, dtype=sig_map.dtype)

    if noise_alm is None:
        return sig_map

    if filter_ell is not None:
        noise_alm = sht.almxfl(noise_alm, filter_ell, lmax=lmax)
    noise_map = sht.alm2map(noise_alm, nside, lmax=lmax, spin=0, nthreads=nthreads)
    return sig_map + noise_map * jnp.asarray(noise_mask, dtype=sig_map.dtype)
