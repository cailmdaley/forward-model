"""Unit tests for River 1 Wave 20: spatially varying shear calibration
m(IQFINAL, n_exp, sky_rms, rho_*) and 2pt/GGL observing-condition coupling
closure (``narcissus.observe.unions_spatial_m_closure``).
"""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.observe.unions_spatial_m_closure import (
    N_LENS_BINS,
    N_TOMO_BINS,
    T_from_moffat_fwhm,
    build_unions_source_nz,
    compute_ggl_xlens_spatial_m_coupling,
    compute_spatial_m_fisher_budget,
    compute_spatial_m_power_and_xi,
    fit_1d_ladder_slope,
    fit_1d_ladder_slope_ratio,
    fit_observing_condition_response,
    gaussian_fwhm_from_T,
    moffat_fwhm_from_T,
    project_spatial_m_maps,
    quadratic_smooth_weight_np,
)


def test_moffat_fwhm_T_roundtrip() -> None:
    fwhm = np.array([0.52, 0.68, 0.85, 1.02])
    T = T_from_moffat_fwhm(fwhm)
    fwhm_back = moffat_fwhm_from_T(T)
    np.testing.assert_allclose(fwhm_back, fwhm, rtol=1e-12)
    assert isinstance(T_from_moffat_fwhm(0.70), float)
    assert isinstance(moffat_fwhm_from_T(0.20), float)
    # ngmix Gaussian T = 2 sigma^2: T = 0.191 arcsec^2 -> FWHM ~ 0.728"
    assert gaussian_fwhm_from_T(0.191) == pytest.approx(2.3548200450309493 * np.sqrt(0.191 / 2.0), rel=1e-12)


def test_fit_observing_condition_response_exact_and_jackknife() -> None:
    rng = np.random.default_rng(42)
    n_tiles = 24
    iq = np.linspace(0.55, 0.88, n_tiles)
    log_sky = rng.normal(0.0, 0.18, size=n_tiles)
    n_exp = rng.uniform(2.0, 6.0, size=n_tiles)
    rho = rng.uniform(2.0, 15.0, size=n_tiles)

    true_beta = np.array(
        [
            [-0.002, -0.040, -0.015, 0.002, -0.0003],
            [-0.001, -0.055, -0.020, 0.003, -0.0002],
            [0.001, -0.070, -0.025, 0.004, -0.0004],
            [0.003, -0.095, -0.032, 0.005, -0.0005],
        ]
    )
    piv = {"iqfinal": 0.69, "log_sky_rms": 0.0, "n_exp": 4.0, "rho_star": 6.0}
    X = np.column_stack(
        [
            np.ones(n_tiles),
            iq - piv["iqfinal"],
            log_sky - piv["log_sky_rms"],
            n_exp - piv["n_exp"],
            rho - piv["rho_star"],
        ]
    )
    y_clean = X @ true_beta.T
    res_clean = fit_observing_condition_response(iq, log_sky, n_exp, rho, y_clean, pivots=piv, ridge=0.0)
    np.testing.assert_allclose(res_clean["beta"], true_beta, atol=1e-10)
    np.testing.assert_allclose(res_clean["r2"], np.ones(N_TOMO_BINS), atol=1e-10)

    # With noise, jackknife errors are finite and positive
    y_noisy = y_clean + rng.normal(0.0, 0.005, size=y_clean.shape)
    res_noisy = fit_observing_condition_response(iq, log_sky, n_exp, rho, y_noisy, pivots=piv)
    assert np.all(np.isfinite(res_noisy["beta_err"]))
    assert np.all(res_noisy["beta_err"] > 0.0)
    assert np.all(np.abs(res_noisy["beta"] - true_beta) < 4.5 * res_noisy["beta_err"])


def test_fit_1d_ladder_slope_recovers_truth() -> None:
    rng = np.random.default_rng(123)
    n_tiles = 12
    x_vals = np.array([0.52, 0.62, 0.72, 0.82, 0.92])
    true_slope = np.array([-0.03, -0.05, -0.07, -0.10])
    true_int = np.array([0.001, -0.001, 0.002, -0.003])
    pivot = 0.72

    y = np.zeros((n_tiles, len(x_vals), N_TOMO_BINS))
    for b in range(N_TOMO_BINS):
        tile_off = rng.normal(0.0, 0.004, size=(n_tiles, 1))
        y[:, :, b] = true_int[b] + true_slope[b] * (x_vals[None, :] - pivot) + tile_off

    res = fit_1d_ladder_slope(x_vals, y, pivot=pivot)
    np.testing.assert_allclose(res["slope"], true_slope, atol=1e-12)
    assert np.all(res["intercept_err"] > 0.0)

    # Ratio-of-sums ladder estimator must recover exact slopes too
    g_true = 0.02
    den = np.full((n_tiles, len(x_vals), N_TOMO_BINS), 50.0)
    num_p = den * g_true * (1.0 + y)
    num_m = -den * g_true * (1.0 + y)
    res_r = fit_1d_ladder_slope_ratio(x_vals, num_p, den, num_m, den, g_true=g_true, pivot=pivot)
    np.testing.assert_allclose(res_r["slope"], true_slope, atol=1e-12)
    assert np.all(res_r["intercept_err"] > 0.0)


def test_project_spatial_m_maps_conditioning_and_weight_response() -> None:
    rng = np.random.default_rng(7)
    n_pix = 5000
    iq = rng.normal(0.69, 0.08, size=n_pix)
    log_sky = rng.normal(0.0, 0.14, size=n_pix)
    rho = rng.uniform(1.0, 12.0, size=n_pix)
    # Weights anti-correlated with seeing (better seeing -> higher weight)
    w = np.clip(1000.0 - 400.0 * (iq - 0.69) + rng.normal(0.0, 50.0, size=n_pix), 100.0, 2000.0)

    slopes_only_cond = {
        "iqfinal": np.array([-0.04, -0.05, -0.06, -0.08]),
        "log_sky_rms": np.array([-0.02, -0.02, -0.03, -0.04]),
        "rho_star": np.zeros(4),
    }
    proj = project_spatial_m_maps(
        {"iqfinal": iq, "log_sky_rms": log_sky, "rho_star": rho},
        slopes_only_cond,
        w,
        conditioned_features=("iqfinal", "log_sky_rms"),
    )
    # Weighted mean of dm_global must be 0
    w_mean_dm = np.sum(w[None, :] * proj["dm_global"], axis=1) / np.sum(w)
    np.testing.assert_allclose(w_mean_dm, 0.0, atol=1e-14)
    # Conditioning on (iqfinal, log_sky_rms) removes 100% of variance when rho_star slope is 0
    np.testing.assert_allclose(proj["sigma2_conditioned"], 0.0, atol=1e-15)
    assert np.all(proj["sigma2_global"] > 0.0)
    # Weight-response shift: negative slope * negative Cov(w, iq) > 0
    assert np.all(proj["weight_response_shift"] > 0.0)


def test_compute_spatial_m_power_and_xi_matches_pixel_variance() -> None:
    import healpy as hp

    nside = 64
    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))
    # Select a large contiguous northern cap (~20% sky)
    fp_mask = theta < np.deg2rad(55.0)
    pix = np.flatnonzero(fp_mask)
    w = np.ones(len(pix), dtype=np.float64)

    # Smooth large-scale spherical-harmonic field so band-limit lmax=128 captures >99% variance
    rng = np.random.default_rng(99)
    ell_in = np.arange(3 * nside)
    cl_in = np.zeros_like(ell_in, dtype=np.float64)
    cl_in[2:40] = 1e-6 / (ell_in[2:40] + 5.0) ** 2
    full_field = hp.synfast(cl_in, nside, lmax=60, new=True)
    dm = np.vstack([full_field[pix], 0.5 * full_field[pix]])
    dm -= np.mean(dm, axis=1, keepdims=True)
    var_pix = np.var(dm, axis=1)

    res = compute_spatial_m_power_and_xi(
        pix,
        nside,
        dm,
        w,
        lmax=128,
        theta_arcmin=np.array([3.0, 30.0, 120.0]),
    )
    assert res["cl_dm"].shape == (2, 2, 129)
    assert res["xi_dm"].shape == (2, 2, 3)
    # Small-angle xi(3') should match pixel variance within ~15% on partial sky
    np.testing.assert_allclose(res["xi_dm"][0, 0, 0], var_pix[0], rtol=0.20)
    np.testing.assert_allclose(res["xi_dm"][1, 1, 0], 0.25 * res["xi_dm"][0, 0, 0], rtol=1e-10)


def test_ggl_xlens_spatial_m_coupling_and_wsys_cancellation() -> None:
    rng = np.random.default_rng(2026)
    n_pix = 8000
    iq = rng.normal(0.69, 0.08, size=n_pix)
    sky = rng.normal(0.0, 0.15, size=n_pix)
    w = np.ones(n_pix, dtype=np.float64)
    X_obs = np.column_stack([iq, sky])

    # Lens counts depend linearly on seeing & sky (amplitude ~10%)
    mu_base = 50.0
    lens_counts = np.zeros((N_LENS_BINS, n_pix), dtype=np.float64)
    for i in range(N_LENS_BINS):
        mod = 1.0 - 0.8 * (iq - 0.69) - 0.3 * sky
        lens_counts[i] = rng.poisson(np.clip(mu_base * mod, 1.0, None))

    # Source Delta m_s(x) correlates with seeing
    dm_s = np.vstack([-0.05 * (b + 1) * (iq - 0.69) for b in range(N_TOMO_BINS)])
    dm_s -= np.mean(dm_s, axis=1, keepdims=True)

    res = compute_ggl_xlens_spatial_m_coupling(lens_counts, X_obs, dm_s, w)
    assert res["delta_xlens_sys"].shape == (N_LENS_BINS, N_TOMO_BINS)
    # Positive coupling: (-0.8 * dIQ) * (-0.05*(b+1) * dIQ) = +0.04*(b+1)*Var(dIQ) > 0
    expected_b3 = 0.8 * 0.20 * np.var(iq)
    np.testing.assert_allclose(res["delta_xlens_sys"][0, 3], expected_b3, rtol=0.15)
    # Post-w_sys coupling should be strongly suppressed relative to pre-w_sys
    assert res["max_abs_delta_xlens_post_wsys"] < 0.25 * res["max_abs_delta_xlens_sys"]


def test_spatial_m_fisher_budget_null_and_sign() -> None:
    z_s, nz_s = build_unions_source_nz()
    z_l = np.linspace(0.0, 1.2, 121)
    nz_l = np.zeros((N_LENS_BINS, len(z_l)))
    for i, z0 in enumerate([0.22, 0.36, 0.50, 0.64, 0.78]):
        raw = np.exp(-0.5 * ((z_l - z0) / 0.07) ** 2)
        nz_l[i] = raw / np.trapezoid(raw, z_l)

    # Exact zero systematic -> 0.000 sigma shift
    res_null = compute_spatial_m_fisher_budget(
        np.zeros((N_TOMO_BINS, N_TOMO_BINS)),
        np.zeros((N_LENS_BINS, N_TOMO_BINS)),
        z_s,
        nz_s,
        probe="cosmic_shear",
        n_ell=12,
    )
    assert res_null["delta_S8_over_sigma"] == pytest.approx(0.0, abs=1e-12)
    assert res_null["delta_Omega_m_over_sigma"] == pytest.approx(0.0, abs=1e-12)
    assert res_null["sigma_S8"] > 0.0

    # Positive xi_dm boosts C_ell^{EE} -> positive Delta S_8
    xi_pos = np.full((N_TOMO_BINS, N_TOMO_BINS), 1e-3)
    res_cs = compute_spatial_m_fisher_budget(
        xi_pos,
        np.zeros((N_LENS_BINS, N_TOMO_BINS)),
        z_s,
        nz_s,
        probe="cosmic_shear",
        n_ell=12,
    )
    assert res_cs["delta_S8_over_sigma"] > 0.0

    # 3x2pt also runs cleanly and responds to GGL delta_xlens
    res_3x2 = compute_spatial_m_fisher_budget(
        xi_pos,
        np.full((N_LENS_BINS, N_TOMO_BINS), -1e-3),
        z_s,
        nz_s,
        z_l=z_l,
        nz_l=nz_l,
        probe="3x2pt",
        n_ell=12,
    )
    assert np.isfinite(res_3x2["delta_S8_over_sigma"])
    assert res_3x2["sigma_S8"] < res_cs["sigma_S8"]


def test_quadratic_smooth_weight_bounds() -> None:
    w = quadratic_smooth_weight_np(np.array([5.0, 20.0, 100.0, 500.0]), np.array([0.2, 1.0, 2.0, 1.0]))
    assert w[0] < w[1] < w[2]
    assert w[3] == 0.0
