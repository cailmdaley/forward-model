"""Tomographic cosmic-shear forward-model recipe: cosmology and latents to catalogue, maps, and bandpowers.

Chain:
    theta -> shell spectra (`cosmology.theory`)
          -> matter shells (`fields.lognormal`, or Gaussian shells)
          -> Born lensing + NLA intrinsic alignments for tomographic bins (`fields.lensing`, `fields.alignments`)
          -> true catalogue `c` at fixed source positions (`galaxies.catalog.paint_sources`)
          -> measured catalogue `c_hat = cond["observe"](c, cond, latents["observe"])`
          -> weighted shear maps per bin `f_hat`
          -> tomographic E-mode shear pseudo-C_l bandpowers `d` (`fields.sht`)

`log_density` evaluates the field-level log posterior of `theta` and `latents["matter"]`
given observed weighted shear maps `data` of shape `(n_bins, 2, npix)`.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import ducc0
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Complex, Float, PRNGKeyArray
import numpy as np
import numpyro.distributions as dist

from ..cosmology import spectra, theory
from ..fields import alignments, lensing, lognormal, sht
from ..galaxies import catalog

__all__ = ["draw_latents", "default_observe", "simulate", "log_density"]

_COSMO_FIELDS = ("omega_m", "omega_b", "h", "n_s", "sigma_8", "A_s", "w0", "m_nu", "log10_T_AGN")


def _cosmology(theta: Mapping[str, Float[ArrayLike, "..."]], cond: Mapping[str, Any]) -> theory.Cosmology:
    base: dict[str, Any] = dict(cond.get("cosmo_fixed", {}))
    for name in _COSMO_FIELDS:
        if name in theta:
            base[name] = theta[name]
    if "sigma_8" in base and "A_s" not in theta:
        base.setdefault("A_s", None)
    return theory.Cosmology(**base)


def _expand_per_galaxy(
    value: Float[ArrayLike, "..."], tomo_bin: Array, n_gal: int, dtype
) -> Float[Array, "n_gal"]:
    arr = jnp.asarray(value, dtype=dtype)
    if arr.ndim == 0:
        return jnp.broadcast_to(arr, (n_gal,))
    if arr.shape == (n_gal,):
        return arr
    return arr[tomo_bin]


def _default_priors(n_bins: int) -> dict[str, dist.Distribution]:
    return {
        "omega_m": dist.Normal(0.315, 0.05),
        "sigma_8": dist.Normal(0.811, 0.05),
        "a_ia": dist.Normal(0.0, 2.0),
        "m": dist.Normal(jnp.zeros(n_bins), 0.02),
        "dz": dist.Normal(jnp.zeros(n_bins), 0.02),
    }


def _galaxy_pixels(cond: Mapping[str, Any]) -> np.ndarray:
    ra = np.asarray(cond["ra"], dtype=np.float64)
    dec = np.asarray(cond["dec"], dtype=np.float64)
    theta = np.radians(90.0 - dec)
    phi = np.radians(np.mod(ra, 360.0))
    return ducc0.healpix.Healpix_Base(int(cond["nside"]), "RING").ang2pix(
        np.column_stack([theta, phi])
    )


def _forward_fields(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> tuple[
    Float[Array, "n_shells npix"],
    Float[Array, "n_bins npix"],
    Float[Array, "n_bins npix"],
    Complex[Array, "n_bins nalm"],
    Complex[Array, "n_bins 2 nalm"],
    Complex[Array, "n_bins 2 nalm"],
]:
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
    z_nz = jnp.asarray(cond["z_nz"], dtype=rdtype)
    nz_shifted = spectra.shift_stretch_nz(
        z_nz, jnp.asarray(cond["nz"], dtype=rdtype), shift=theta["dz"]
    )

    z_eff = jnp.asarray([s.zeff for s in shells], dtype=rdtype)
    w_lens = jnp.stack([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells]).astype(rdtype)
    d_h = jnp.asarray(theory.C_KMS / 100.0, dtype=rdtype) / jnp.asarray(cosmo.h, dtype=rdtype)
    chi = theory.comoving_distance(cosmo, z_eff) / d_h
    h_over_h0 = theory.hubble_e(cosmo, z_eff)
    chi_nz = theory.comoving_distance(cosmo, z_nz) / d_h

    dz_grid = jnp.diff(z_nz)
    trap_w = 0.5 * (
        jnp.concatenate([dz_grid, jnp.zeros(1, dtype=rdtype)])
        + jnp.concatenate([jnp.zeros(1, dtype=rdtype), dz_grid])
    )
    nz_weights = nz_shifted * trap_w[None, :]

    born = lensing.born_lensing(
        delta,
        z_eff,
        w_lens,
        chi,
        h_over_h0,
        cosmo.omega_m,
        quadrature=bool(cond.get("quadrature", True)),
        nz_weights=nz_weights,
        chi_sources=chi_nz,
        return_shells=False,
    )
    kappa_lens = born.kappa_sources

    p_bs = alignments.shell_nz_weights(shells, np.asarray(cond["z_nz"]), nz_shifted)
    f_ia = alignments.nla_amplitude(
        cosmo,
        z_eff,
        a_ia=theta["a_ia"],
        eta=theta.get("eta_ia", 0.0),
        z_pivot=float(cond.get("z_pivot_ia", 0.62)),
    )
    kappa_ia = alignments.intrinsic_convergence(delta, f_ia, weights=p_bs)

    niter = cond.get("kappa_niter", 1)
    weights = cond.get("kappa_weights", "uniform")
    kappa_alm = jnp.stack(
        [lensing.kappa_to_alm(k, lmax=lmax, niter=niter, weights=weights, nthreads=nthreads) for k in kappa_lens],
        axis=0,
    )
    shear_alm = jnp.stack(
        [lensing.kappa_alm_to_shear_alm(a, lmax=lmax) for a in kappa_alm], axis=0
    )
    ia_alm = jnp.stack(
        [lensing.kappa_to_shear_alm(k, lmax=lmax, niter=niter, weights=weights, nthreads=nthreads) for k in kappa_ia],
        axis=0,
    )
    return delta, kappa_lens, kappa_ia, kappa_alm, shear_alm, ia_alm


def _paint_catalog(
    kappa_alm: Complex[Array, "n_bins nalm"],
    shear_alm: Complex[Array, "n_bins 2 nalm"],
    ia_alm: Complex[Array, "n_bins 2 nalm"],
    e_mod: Float[Array, "n_gal"],
    rotation_angle: Float[Array, "n_gal"],
    cond: Mapping[str, Any],
) -> dict[str, Array]:
    ra = cond["ra"]
    dec = cond["dec"]
    tomo_bin = np.asarray(cond["tomo_bin"], dtype=np.int64)
    nthreads = int(cond.get("nthreads", 1))
    lmax = int(cond["lmax"])
    gamma_ia = alignments.intrinsic_shear_at(ra, dec, ia_alm, index=tomo_bin, nthreads=nthreads)
    painted = catalog.paint_sources(
        ra,
        dec,
        e_mod,
        weight=cond.get("weight"),
        kappa_alm=kappa_alm,
        shear_alm=shear_alm,
        tomo_bin=tomo_bin,
        rotation_angle=rotation_angle,
        intrinsic_shear=gamma_ia,
        reduced_shear=bool(cond.get("reduced_shear", True)),
        composition=cond.get("composition", "seitz_schneider"),
        spin2=cond.get("spin2", "IAU"),
        lmax=lmax,
        nthreads=nthreads,
    )
    return {
        "ra": painted.ra,
        "dec": painted.dec,
        "e1": painted.e1,
        "e2": painted.e2,
        "e1_noise": painted.e1_noise,
        "e2_noise": painted.e2_noise,
        "g1_true": painted.g1_true,
        "g2_true": painted.g2_true,
        "kappa_true": painted.kappa_true,
        "tomo_bin": painted.tomo_bin,
        "weight": painted.weight,
    }


def _weighted_shear_maps(
    c_hat: Mapping[str, Array],
    cond: Mapping[str, Any],
) -> tuple[Float[Array, "n_bins 2 npix"], Float[Array, "n_bins"]]:
    nside = int(cond["nside"])
    npix = sht.nside2npix(nside)
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    pix = jnp.asarray(_galaxy_pixels(cond), dtype=jnp.int32)
    tomo_bin = jnp.asarray(c_hat["tomo_bin"], dtype=jnp.int32)
    e1 = jnp.asarray(c_hat["e1"])
    e2 = jnp.asarray(c_hat["e2"])
    dtype = e1.dtype
    w = jnp.asarray(c_hat["weight"], dtype=dtype)
    resp = jnp.asarray(c_hat.get("response", jnp.ones_like(w)), dtype=dtype)
    sign = -1.0 if cond.get("spin2", "IAU") == "IAU" else 1.0

    maps = []
    norms = []
    for b in range(n_bins):
        w_b = jnp.where(tomo_bin == b, w, 0.0)
        w_sum = jnp.maximum(jnp.sum(w_b), 1e-30)
        r_mean = jnp.sum(w_b * resp) / w_sum
        w_mean = w_sum / npix
        norm = r_mean * w_mean
        g1_map = jnp.zeros(npix, dtype=dtype).at[pix].add(w_b * e1) / norm
        g2_map = jnp.zeros(npix, dtype=dtype).at[pix].add(w_b * (sign * e2)) / norm
        maps.append(jnp.stack([g1_map, g2_map], axis=0))
        norms.append(norm)
    return jnp.stack(maps, axis=0), jnp.stack(norms, axis=0)


def default_observe(
    c: Mapping[str, ArrayLike],
    cond: Mapping[str, Any],
    latents: Float[ArrayLike, "2 n_gal"],
) -> dict[str, Array]:
    """Default observation model: apply shear response and `m`, add Gaussian measurement noise."""
    e1 = jnp.asarray(c["e1"])
    e2 = jnp.asarray(c["e2"])
    dtype = e1.dtype
    n_gal = e1.shape[0]
    tomo_bin = jnp.asarray(c["tomo_bin"], dtype=jnp.int32)
    z = jnp.asarray(latents, dtype=dtype)

    resp = _expand_per_galaxy(cond.get("response", 1.0), tomo_bin, n_gal, dtype)
    m = _expand_per_galaxy(cond.get("m", 0.0), tomo_bin, n_gal, dtype)
    sigma_meas = _expand_per_galaxy(cond.get("sigma_meas", 0.0), tomo_bin, n_gal, dtype)
    gain = resp * (1.0 + m)

    if "e1_noise" in c and "e2_noise" in c:
        e1_n = jnp.asarray(c["e1_noise"], dtype=dtype)
        e2_n = jnp.asarray(c["e2_noise"], dtype=dtype)
        e1_hat = e1_n + gain * (e1 - e1_n) + sigma_meas * z[0]
        e2_hat = e2_n + gain * (e2 - e2_n) + sigma_meas * z[1]
    else:
        e1_hat = gain * e1 + sigma_meas * z[0]
        e2_hat = gain * e2 + sigma_meas * z[1]

    w_hat = jnp.asarray(c["weight"], dtype=dtype) * _expand_per_galaxy(
        cond.get("obs_weight", 1.0), tomo_bin, n_gal, dtype
    )
    return {
        "ra": jnp.asarray(c["ra"]),
        "dec": jnp.asarray(c["dec"]),
        "e1": e1_hat,
        "e2": e2_hat,
        "weight": w_hat,
        "response": resp,
        "tomo_bin": tomo_bin,
    }


def draw_latents(key: PRNGKeyArray, cond: Mapping[str, Any]) -> dict[str, Float[Array, "..."]]:
    """Draw unit-normal and uniform-[0, 1) latents for matter, intrinsic shapes, and observation."""
    lmax = int(cond["lmax"])
    n_shells = len(cond["shells"])
    n_gal = int(np.shape(cond["ra"])[0])
    dtype = cond.get("dtype", jnp.float64 if jax.config.jax_enable_x64 else jnp.float32)

    k_matter, k_emod, k_rot, k_obs = jax.random.split(key, 4)
    draw_obs = cond.get("draw_observe_latents")
    obs_latents = (
        draw_obs(k_obs, cond)
        if draw_obs is not None
        else jax.random.normal(k_obs, (2, n_gal), dtype=dtype)
    )
    return {
        "matter": jax.random.normal(k_matter, (n_shells, (lmax + 1) ** 2), dtype=dtype),
        "e_mod": jax.random.uniform(k_emod, (n_gal,), dtype=dtype),
        "rotation": jax.random.uniform(k_rot, (n_gal,), dtype=dtype),
        "observe": obs_latents,
    }


def simulate(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    cond: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the deterministic tomographic cosmic-shear forward model and return the full trace."""
    lmax = int(cond["lmax"])
    nthreads = int(cond.get("nthreads", 1))
    delta, kappa_lens, kappa_ia, kappa_alm, shear_alm, ia_alm = _forward_fields(theta, latents, cond)

    rdtype = delta.dtype
    n_gal = int(np.shape(cond["ra"])[0])
    tomo_bin = jnp.asarray(cond["tomo_bin"], dtype=jnp.int32)
    sigma_e = _expand_per_galaxy(cond.get("sigma_e", 0.26), tomo_bin, n_gal, rdtype)
    u_mod = jnp.clip(jnp.asarray(latents["e_mod"], dtype=rdtype), 1e-12, 1.0 - 1e-12)
    e_mod = sigma_e * jnp.sqrt(-2.0 * jnp.log(u_mod))
    rotation_angle = (2.0 * math.pi) * jnp.asarray(latents["rotation"], dtype=rdtype)

    c = _paint_catalog(kappa_alm, shear_alm, ia_alm, e_mod, rotation_angle, cond)

    observe_fn = cond.get("observe", default_observe)
    obs_cond = {**cond, "m": theta["m"]}
    c_hat = observe_fn(c, obs_cond, latents["observe"])

    f_hat, _ = _weighted_shear_maps(c_hat, cond)

    n_bins = f_hat.shape[0]
    niter = int(cond.get("map2alm_niter", 0))
    alm_e = jnp.stack(
        [sht.map2alm(f_hat[b], lmax, spin=2, niter=niter, nthreads=nthreads)[0] for b in range(n_bins)],
        axis=0,
    )
    bp_win = jnp.asarray(
        spectra.bandpower_windows(np.asarray(cond["ell_edges"]), lmax), dtype=rdtype
    )
    pairs = [
        bp_win @ sht.alm2cl(alm_e[a], alm_e[b], lmax=lmax)
        for a in range(n_bins)
        for b in range(a, n_bins)
    ]
    d = jnp.stack(pairs, axis=0)

    return {
        "f": {
            "delta": delta,
            "kappa": kappa_lens,
            "kappa_ia": kappa_ia,
            "shear_alm": shear_alm + ia_alm,
        },
        "c": c,
        "c_hat": c_hat,
        "f_hat": f_hat,
        "d": d,
    }


def log_density(
    theta: Mapping[str, Float[ArrayLike, "..."]],
    latents: Mapping[str, Float[ArrayLike, "..."]],
    data: Float[ArrayLike, "n_bins 2 npix"],
    cond: Mapping[str, Any],
) -> Float[Array, ""]:
    """Field-level log posterior of `theta` and `latents['matter']` given weighted shear maps."""
    n_bins = int(np.asarray(cond["nz"]).shape[0])
    priors = cond.get("priors", _default_priors(n_bins))
    log_prior = sum(
        (jnp.sum(priors[name].log_prob(jnp.asarray(val))) for name, val in theta.items() if name in priors),
        jnp.asarray(0.0),
    )

    z_matter = jnp.asarray(latents["matter"])
    log_latents = -0.5 * jnp.sum(z_matter * z_matter)

    delta, _, _, kappa_alm, shear_alm, ia_alm = _forward_fields(theta, latents, cond)
    rdtype = delta.dtype
    n_gal = int(np.shape(cond["ra"])[0])
    zeros_gal = jnp.zeros(n_gal, dtype=rdtype)
    c_sig = _paint_catalog(kappa_alm, shear_alm, ia_alm, zeros_gal, zeros_gal, cond)

    observe_fn = cond.get("observe", default_observe)
    obs_cond = {**cond, "m": theta["m"]}
    c_hat_sig = observe_fn(c_sig, obs_cond, jnp.zeros((2, n_gal), dtype=rdtype))
    model_f_hat, norms = _weighted_shear_maps(c_hat_sig, cond)

    nside = int(cond["nside"])
    npix = sht.nside2npix(nside)
    pix = jnp.asarray(_galaxy_pixels(cond), dtype=jnp.int32)
    tomo_bin = jnp.asarray(c_hat_sig["tomo_bin"], dtype=jnp.int32)
    w = jnp.asarray(c_hat_sig["weight"], dtype=rdtype)
    sigma_e = _expand_per_galaxy(cond.get("sigma_e", 0.26), tomo_bin, n_gal, rdtype)
    sigma_meas = _expand_per_galaxy(cond.get("sigma_meas", 0.0), tomo_bin, n_gal, rdtype)
    gal_var = sigma_e * sigma_e + sigma_meas * sigma_meas

    var_maps = []
    for b in range(n_bins):
        w_b = jnp.where(tomo_bin == b, w, 0.0)
        v_b = jnp.zeros(npix, dtype=rdtype).at[pix].add((w_b * w_b) * gal_var) / (norms[b] ** 2)
        var_maps.append(v_b)
    var_pix = jnp.stack(var_maps, axis=0)  # (n_bins, npix)
    observed = var_pix > 0.0
    sigma_pix = jnp.sqrt(jnp.where(observed, var_pix, 1.0))[:, None, :]

    log_like = jnp.where(
        observed[:, None, :],
        dist.Normal(model_f_hat, sigma_pix).log_prob(jnp.asarray(data, dtype=rdtype)),
        0.0,
    ).sum()
    return log_prior + log_latents + log_like
