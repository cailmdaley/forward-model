"""Unit and gradient tests for `narcissus.population_mirror`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.galaxies import population as pop
from narcissus import population_mirror as pm

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def unions_tables():
    return pop.sed_tables(pm.UNIONS_BANDS)


def test_differentiable_photoz_accuracy_and_gradients(unions_tables):
    params = pop.default_params()
    z_grid, templates = pm.build_sed_mixture_grid(unions_tables)
    z_true = jnp.array([0.25, 0.42, 0.58, 0.74, 0.88], dtype=jnp.float64)
    pop_idx = jnp.array([1, 1, 0, 1, 0], dtype=jnp.int32)
    props = pop.sample_galaxy_properties(
        params.galaxies,
        unions_tables,
        z_true,
        pop_idx,
        jax.random.key(42),
        mag_limit=22.0,
        band="panstarrs-i",
    )
    noise = pm.unions_default_noise(depth_scatter=0.0)
    obs = pop.observe(props.flux, props.hlr, jax.random.key(7), noise, detection_band=2)

    pz = pm.differentiable_photoz(obs.flux, obs.flux_err, z_grid, templates)
    assert pz.z_phot.shape == (5,)
    assert np.all(np.isfinite(pz.z_phot))
    assert np.all(pz.sigma_z > 0.0)
    assert np.all((pz.odds >= 0.0) & (pz.odds <= 1.0001))

    # Higher noise must increase median photo-z uncertainty
    pz_noisy = pm.differentiable_photoz(obs.flux, 2.5 * obs.flux_err, z_grid, templates)
    assert float(jnp.median(pz_noisy.sigma_z)) > float(jnp.median(pz.sigma_z))

    # Exact JAX gradient vs central finite difference wrt flux scaling
    def _loss(scale: jax.Array) -> jax.Array:
        est = pm.differentiable_photoz(scale * obs.flux, obs.flux_err, z_grid, templates)
        return jnp.sum(est.z_phot + est.sigma_z + est.odds)

    g_ad = float(jax.grad(_loss)(jnp.asarray(1.0)))
    eps = 1e-5
    g_fd = float((_loss(jnp.asarray(1.0 + eps)) - _loss(jnp.asarray(1.0 - eps))) / (2.0 * eps))
    assert np.isclose(g_ad, g_fd, rtol=1e-4, atol=1e-6)


def test_differentiable_magnification_alpha_matches_fd(unions_tables):
    params = pop.default_params()
    z_grid, templates = pm.build_sed_mixture_grid(unions_tables)
    field = pop.sample_population(
        params,
        unions_tables,
        area=0.08,
        key=jax.random.key(101),
        mag_limit=23.2,
        band="panstarrs-i",
    )
    is_gal = field.object_type == 0
    flux_true = jnp.asarray(field.flux[is_gal], dtype=jnp.float64)
    hlr_true = jnp.asarray(field.hlr[is_gal], dtype=jnp.float64)
    noise = pm.unions_default_noise(depth_scatter=0.0)
    sel = pm.FrostzSelectionParams(use_quality_cut=True)
    key_obs = jax.random.key(202)

    ad_full = pm.differentiable_magnification_alpha(
        flux_true, hlr_true, key_obs, noise, z_grid, templates, sel, include_size_mag=True
    )
    fd_soft = pm.fd_magnification_alpha(
        flux_true, hlr_true, key_obs, noise, z_grid, templates, sel,
        dkappa=1e-4, include_size_mag=True, soft=True,
    )
    assert ad_full.alpha_mag.shape == (5,)
    assert np.allclose(ad_full.alpha_mag, fd_soft.alpha_mag, rtol=1e-3, atol=1e-3)
    assert np.allclose(ad_full.c_mag, 2.0 * (ad_full.alpha_mag - 1.0))
    assert np.allclose(ad_full.s_eff, 0.4 * ad_full.alpha_mag)

    # Size magnification + finite GAaP aperture should differ cleanly from flux-only
    ad_flux = pm.differentiable_magnification_alpha(
        flux_true, hlr_true, key_obs, noise, z_grid, templates, sel, include_size_mag=False
    )
    assert np.all(np.isfinite(ad_flux.alpha_mag))
    assert np.any(np.abs(ad_full.alpha_mag - ad_flux.alpha_mag) > 1e-4)


def test_spatial_noise_from_unions_sp():
    names = ["depth_u", "depth_g", "depth_r", "depth_i", "depth_z", "seeing_T", "ebv_dust"]
    # Pixel 0: median; Pixel 1: shallower by 0.5 mag, worse seeing, higher dust
    X = np.array(
        [
            [1.8, 2.8, 2.6, 1.6, 1.5, 0.20, 0.02],
            [1.3, 2.3, 2.1, 1.1, 1.0, 0.30, 0.08],
            [1.8, 2.8, 2.6, 1.6, 1.5, 0.20, 0.02],
        ],
        dtype=np.float64,
    )
    noise, dust = pm.spatial_noise_from_unions_sp(X, names)
    sky = np.asarray(noise.sky_noise)
    psf = np.asarray(noise.psf_hlr)
    assert sky.shape == (3, 5)
    assert np.allclose(sky[1] / sky[0], 10.0 ** (0.4 * 0.5), rtol=1e-6)
    assert psf[1] > psf[0]
    # u-band dust attenuation must exceed z-band attenuation
    assert dust[1, 0] < dust[1, 4] < 1.0


def test_population_splits_and_stars_and_fisher(unions_tables):
    params = pop.default_params()
    field = pop.sample_population(
        params,
        unions_tables,
        area=0.05,
        key=jax.random.key(303),
        mag_limit=24.5,
        band="cfht_megacam-r",
    )
    noise = pm.unions_default_noise(depth_scatter=0.1)
    obs = pop.observe(
        jnp.asarray(field.flux), jnp.asarray(field.hlr), jax.random.key(404), noise, detection_band=2
    )
    summary = pm.summarize_population_splits_and_stars(field, obs)
    assert np.isclose(summary.f_blue_small + summary.f_blue_large + summary.f_red, 1.0, atol=1e-6)
    assert np.isclose(np.trapezoid(summary.nz_all, summary.z_grid), 1.0, rtol=1e-3)
    assert summary.f_star_total >= 0.0
    assert summary.mean_z_blue_small > summary.mean_z_blue_large  # larger angular size -> lower z

    # Exact linear Fisher recovery check
    J = np.array([[2.0, 0.5], [0.3, 1.5], [1.0, -0.7]], dtype=np.float64)
    C = np.diag([0.04, 0.09, 0.05])
    dtheta_true = np.array([0.02, -0.015])
    res = pm.linear_fisher_bias(J, C, J @ dtheta_true, ("S8", "Omega_m"))
    assert np.allclose(res.bias, dtheta_true, rtol=1e-10)
    assert res.fom_s8_om > 0.0
