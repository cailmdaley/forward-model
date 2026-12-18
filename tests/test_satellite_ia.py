"""Unit tests for narcissus.measure.satellite_ia under live jaxtyping+beartype."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from narcissus.galaxies import halo_alignments as ha
from narcissus.measure.satellite_ia import (
    comoving_transverse_distance_mpc_h,
    ellipticity_from_pa_axis_ratio,
    fit_constant_amplitude,
    forecast_unions_satellite_ia_shift,
    jackknife_binned_profile,
    tangential_cross_components,
    translate_to_narcissus_halo_ia,
)


def test_pa_conventions_and_sign_consistency() -> None:
    """Verify PA-to-(e1, e2) conventions and radial vs tangential signs."""
    q = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    eps_mag = (1.0 - 0.5) / (1.0 + 0.5)  # 1/3

    # CCW from East: 0=E-W (+e1), 45=NE (+e2), 90=N-S (-e1), 135=NW (-e2)
    e1, e2 = ellipticity_from_pa_axis_ratio(
        np.array([0.0, 45.0, 90.0, 135.0]), q, convention="ccw_from_east", definition="epsilon"
    )
    np.testing.assert_allclose(e1, [eps_mag, 0.0, -eps_mag, 0.0], atol=1e-12)
    np.testing.assert_allclose(e2, [0.0, eps_mag, 0.0, -eps_mag], atol=1e-12)

    # Astronomical East of North: 0=N-S (-e1), 45=NE (+e2), 90=E-W (+e1), 135=NW (-e2)
    e1_eon, e2_eon = ellipticity_from_pa_axis_ratio(
        np.array([0.0, 45.0, 90.0, 135.0]), q, convention="east_of_north", definition="epsilon"
    )
    np.testing.assert_allclose(e1_eon, [-eps_mag, 0.0, eps_mag, 0.0], atol=1e-12)
    np.testing.assert_allclose(e2_eon, [0.0, eps_mag, 0.0, -eps_mag], atol=1e-12)

    # SExtractor THETA_IMAGE (CCW from West=+x toward North=+y):
    # 0=W-E (+e1), 45=NW (-e2), 90=N-S (-e1), -45=NE (+e2)
    e1_sx, e2_sx = ellipticity_from_pa_axis_ratio(
        np.array([0.0, 45.0, 90.0, -45.0]), q, convention="sextractor_image", definition="epsilon"
    )
    np.testing.assert_allclose(e1_sx, [eps_mag, 0.0, -eps_mag, 0.0], atol=1e-12)
    np.testing.assert_allclose(e2_sx, [0.0, -eps_mag, 0.0, eps_mag], atol=1e-12)


def test_tangential_cross_matches_narcissus_halo_alignments() -> None:
    """Verify exact sign & numerical match against narcissus.galaxies.halo_alignments.satellite_radial_unit."""
    import jax

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(42)
    n = 200
    ra_h = rng.uniform(130.0, 220.0, n)
    dec_h = rng.uniform(45.0, 75.0, n)
    # Place satellites at random small offsets around hosts
    dra = rng.normal(0.0, 0.05, n) / np.cos(np.deg2rad(dec_h))
    ddec = rng.normal(0.0, 0.05, n)
    ra_s = ra_h + dra
    dec_s = dec_h + ddec

    # Pure radial unit template from narcissus.galaxies.halo_alignments
    u1, u2 = ha.satellite_radial_unit(
        jnp.asarray(ra_s, dtype=jnp.float64),
        jnp.asarray(dec_s, dtype=jnp.float64),
        jnp.asarray(ra_h, dtype=jnp.float64),
        jnp.asarray(dec_h, dtype=jnp.float64),
    )
    u1_np, u2_np = np.asarray(u1, dtype=np.float64), np.asarray(u2, dtype=np.float64)

    # Purely radial alignment (a_s = +0.05) -> gamma_t = -0.05, gamma_x = 0
    gt_rad, gx_rad = tangential_cross_components(ra_h, dec_h, ra_s, dec_s, 0.05 * u1_np, 0.05 * u2_np)
    np.testing.assert_allclose(gt_rad, -0.05, atol=1e-10)
    np.testing.assert_allclose(gx_rad, 0.0, atol=1e-10)

    # Purely tangential alignment (-0.05 * u) -> gamma_t = +0.05, gamma_x = 0
    gt_tan, gx_tan = tangential_cross_components(ra_h, dec_h, ra_s, dec_s, -0.05 * u1_np, -0.05 * u2_np)
    np.testing.assert_allclose(gt_tan, +0.05, atol=1e-10)
    np.testing.assert_allclose(gx_tan, 0.0, atol=1e-10)

    # 45-degree rotated (+e2_rot = (-u2, u1)) -> gamma_t = 0, |gamma_x| = 0.05
    gt_45, gx_45 = tangential_cross_components(ra_h, dec_h, ra_s, dec_s, -0.05 * u2_np, 0.05 * u1_np)
    np.testing.assert_allclose(gt_45, 0.0, atol=1e-10)
    np.testing.assert_allclose(np.abs(gx_45), 0.05, atol=1e-10)


def test_jackknife_profile_recovers_injected_red_blue_and_null() -> None:
    """Synthetic 3D satellite catalog recovers injected radial red IA, null blue IA, and zero cross."""
    rng = np.random.default_rng(12345)
    n = 40_000
    rp_edges = np.geomspace(0.05, 10.0, 9)
    r_p = np.exp(rng.uniform(np.log(0.05), np.log(10.0), n))
    patch_id = rng.integers(0, 36, size=n, dtype=np.int64)
    w = np.ones(n, dtype=np.float64)

    # Inject radial red signal (-0.025 inside 1 Mpc/h, -0.005 outside) + shape noise 0.25
    gt_true = np.where(r_p < 1.0, -0.025, -0.005)
    gt = gt_true + rng.normal(0.0, 0.25, n)
    gx = rng.normal(0.0, 0.25, n)

    prof = jackknife_binned_profile(r_p, gt, gx, w, patch_id, rp_edges, n_patches=36)
    assert prof["n_jk_active"] == 36
    mask_1h = prof["rp_mid"] < 1.0
    fit_t = fit_constant_amplitude(prof["gamma_t"], prof["cov_t"], mask=mask_1h, n_jk=36)
    fit_x = fit_constant_amplitude(prof["gamma_x"], prof["cov_x"], mask=mask_1h, n_jk=36)

    assert abs(fit_t["mean"] - (-0.025)) < 3.5 * fit_t["err"]
    assert fit_t["snr"] < -4.0
    assert abs(fit_x["snr"]) < 3.0


def test_comoving_distance_and_narcissus_translation() -> None:
    """Verify comoving distance accuracy and empirical-to-narcissus prior & Fisher forecast."""
    chi = comoving_transverse_distance_mpc_h(np.array([0.0, 0.2, 0.5, 1.0]), omega_m=0.315)
    assert chi[0] == 0.0
    # Exact flat-LCDM Om=0.315 values in Mpc/h: z=0.2 ~ 570.0, z=0.5 ~ 1316.9, z=1.0 ~ 2292.5
    assert 565.0 < chi[1] < 575.0
    assert 1310.0 < chi[2] < 1325.0
    assert 2288.0 < chi[3] < 2298.0

    tr = translate_to_narcissus_halo_ia(
        gamma_t_1h_red=-0.020,
        err_1h_red=0.005,
        gamma_t_1h_blue=+0.002,
        err_1h_blue=0.004,
        f_red_unions=0.25,
        f_sat_unions=0.25,
    )
    assert np.isclose(tr["a_s_red"], +0.020)
    assert np.isclose(tr["a_s_blue"], -0.002)
    assert np.isclose(tr["a_s_eff_unions"], 0.25 * 0.020 + 0.75 * (-0.002))

    fc = forecast_unions_satellite_ia_shift(tr["a_s_eff_unions"])
    assert np.isfinite(fc["delta_s8_sigma_cs_2pt"])
    assert np.isfinite(fc["delta_s8_sigma_3x2pt_6mpch"])
    assert np.isfinite(fc["delta_s8_sigma_b2pt_nside1024"])
    assert abs(fc["delta_s8_sigma_3x2pt_6mpch"]) < abs(fc["delta_s8_sigma_cs_2pt"])
    assert fc["within_0p3sigma_budget"] == 1.0
