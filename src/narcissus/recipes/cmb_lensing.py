"""CMB-lensing forward-model recipe: cosmology and matter latents to map and bandpowers.

Chain:
    theta -> shell spectra (`cosmology.theory`)
          -> matter shells (`fields.lognormal`, or Gaussian shells)
          -> Born CMB-lensing convergence (+ optional high-z Gaussian tail) (`fields.lensing`)
          -> observed masked noisy map `f_hat`
          -> pseudo-C_l bandpowers `d` (`fields.sht`)

`log_density` evaluates the field-level log posterior of `theta` and the field latents
given an observed map `data`, using `numpyro.distributions`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float, PRNGKeyArray
import numpy as np
import numpyro.distributions as dist

from ..cosmology import spectra, theory
from ..fields import lensing, lognormal, sht

__all__ = ["draw_latents", "simulate", "log_density"]

_COSMO_FIELDS = ("omega_m", "omega_b", "h", "n_s", "sigma_8", "A_s", "w0", "m_nu", "log10_T_AGN")


def _cosmology(theta: Mapping[str, Float[ArrayLike, "..."]], cond: Mapping[str, Any]) -> theory.Cosmology:
    base: dict[str, Any] = dict(cond.get("cosmo_fixed", {}))
    for name in _COSMO_FIELDS:
        if name in theta:
            base[name] = theta[name]
    if "sigma_8" in base and "A_s" not in theta:
        base.setdefault("A_s", None)
    return theory.Cosmology(**base)


def _default_priors() -> dict[str, dist.Distribution]:
    return {
        "omega_m": dist.Normal(0.315, 0.05),
        "sigma_8": dist.Normal(0.811, 0.05),
    }


def _forward_signal(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> tuple[Float[Array, "n_shells npix"], Float[Array, "npix"]]:
    """Deterministic noiseless matter shells `delta` and full-sky `kappa_cmb`."""
    cosmo = _cosmology(theta, cond)
    shells = cond["shells"]
    nside = int(cond["nside"])
    lmax = int(cond["lmax"])
    ncorr = cond.get("ncorr")
    ncorr_full = int(cond.get("ncorr_full_below_ell", 0))
    nthreads = int(cond.get("nthreads", 1))
    pk_fn = cond.get("pk_fn", theory.nonlinear_matter_power)

    shell_cls = theory.shell_cls_from_pk(
        cosmo, shells, lmax, pk_fn, method=cond.get("shell_cls_method", "hybrid")
    )

    z_matter = jnp.asarray(latents["matter"])
    if cond.get("matter_model", "lognormal") == "gaussian":
        alms = lognormal.correlate_latents(
            shell_cls, z_matter, lmax=lmax, ncorr=ncorr, ncorr_full_below_ell=ncorr_full
        )
        delta = jnp.stack(
            [sht.alm2map(alms[i], nside, lmax=lmax, spin=0, nthreads=nthreads) for i in range(len(shells))],
            axis=0,
        )
    else:
        delta = lognormal.lognormal_shells(
            shell_cls,
            z_matter,
            nside,
            shifts=cond.get("shifts", 1.0),
            lmax=lmax,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full,
            nthreads=nthreads,
        )

    rdtype = delta.dtype
    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    w_lens = jnp.stack([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells]).astype(rdtype)
    d_h = jnp.asarray(theory.C_KMS / 100.0, dtype=rdtype) / jnp.asarray(cosmo.h, dtype=rdtype)
    chi = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)
    z_cmb = float(cond.get("z_cmb", spectra.Z_CMB))
    chi_cmb = theory.comoving_distance(cosmo, jnp.asarray(z_cmb, dtype=rdtype), n_quad=256) / d_h

    tail_kw: dict[str, Any] = {}
    if cond.get("include_tail", True):
        cl_cmb_full = spectra.angular_cls(
            cosmo,
            [spectra.CMBLensing(z_source=z_cmb)],
            np.arange(lmax + 1),
            pk_fn,
            pk_lin_fn=cond.get("pk_lin_fn"),
            ell_limber=int(cond.get("ell_limber", -1)),
            n_z=int(cond.get("spectra_nz", 201)),
        )[0, 0]
        tail_kw = dict(
            cl_cmb_full=cl_cmb_full,
            shell_cls=shell_cls,
            ncorr=ncorr,
            ncorr_full_below_ell=ncorr_full,
            tail_latents=jnp.asarray(latents["tail"], dtype=rdtype),
        )

    kappa = lensing.born_cmb_convergence(
        delta,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        chi_cmb,
        cosmo.omega_m,
        quadrature=bool(cond.get("quadrature", True)),
        lmax=lmax,
        nthreads=nthreads,
        **tail_kw,
    )
    return delta, kappa


def draw_latents(key: PRNGKeyArray, cond: Mapping[str, Any]) -> dict[str, Float[Array, "..."]]:
    """Draw unit-normal latents for matter shells, optional high-z tail, and pixel noise."""
    nside = int(cond["nside"])
    lmax = int(cond["lmax"])
    n_shells = len(cond["shells"])
    n_real = (lmax + 1) ** 2
    npix = sht.nside2npix(nside)
    dtype = cond.get("dtype", jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)

    k_matter, k_tail, k_noise = jax.random.split(key, 3)
    latents: dict[str, Array] = {
        "matter": jax.random.normal(k_matter, (n_shells, n_real), dtype=dtype),
        "noise": jax.random.normal(k_noise, (npix,), dtype=dtype),
    }
    if cond.get("include_tail", True):
        latents["tail"] = jax.random.normal(k_tail, (n_real,), dtype=dtype)
    return latents


def simulate(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the deterministic CMB-lensing forward model and return the full trace."""
    lmax = int(cond["lmax"])
    nthreads = int(cond.get("nthreads", 1))
    delta, kappa = _forward_signal(theta, latents, cond)

    mask = jnp.asarray(cond["mask"], dtype=kappa.dtype)
    noise_sigma = jnp.asarray(cond["noise_sigma"], dtype=kappa.dtype)
    f_hat = mask * (kappa + noise_sigma * jnp.asarray(latents["noise"], dtype=kappa.dtype))

    alm_hat = sht.map2alm(
        f_hat, lmax, spin=0, niter=int(cond.get("map2alm_niter", 0)), nthreads=nthreads
    )
    cl_hat = sht.alm2cl(alm_hat, lmax=lmax)
    bp_win = jnp.asarray(
        spectra.bandpower_windows(np.asarray(cond["ell_edges"]), lmax), dtype=cl_hat.dtype
    )
    d = bp_win @ cl_hat

    return {
        "f": {"delta": delta, "kappa": kappa},
        "f_hat": f_hat,
        "d": d,
    }


def log_density(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    data: Float[ArrayLike, "npix"],
    cond: Mapping[str, Any],
) -> Float[Array, ""]:
    """Field-level log posterior of `theta` and field latents given an observed kappa map."""
    priors = cond.get("priors", _default_priors())
    log_prior = sum(
        (jnp.sum(priors[name].log_prob(jnp.asarray(val))) for name, val in theta.items() if name in priors),
        jnp.asarray(0.0),
    )

    z_matter = jnp.asarray(latents["matter"])
    log_latents = -0.5 * jnp.sum(z_matter * z_matter)
    if cond.get("include_tail", True):
        z_tail = jnp.asarray(latents["tail"])
        log_latents = log_latents - 0.5 * jnp.sum(z_tail * z_tail)

    _, kappa = _forward_signal(theta, latents, cond)
    mask = jnp.asarray(cond["mask"], dtype=kappa.dtype)
    noise_sigma = jnp.asarray(cond["noise_sigma"], dtype=kappa.dtype)
    observed = mask > 0.0
    scale = jnp.where(observed, mask * noise_sigma, 1.0)
    log_like = jnp.where(
        observed,
        dist.Normal(mask * kappa, scale).log_prob(jnp.asarray(data, dtype=kappa.dtype)),
        0.0,
    ).sum()
    return log_prior + log_latents + log_like
