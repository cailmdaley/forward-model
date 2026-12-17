"""Unit tests for ``narcissus.images.psf.astrometric_dcr_decoupling``."""

from __future__ import annotations

import numpy as np
import pytest

from narcissus.images.psf.astrometric_dcr_decoupling import (
    EmpiricalOffsetModel,
    apply_tile_affine,
    compute_centroid_residuals_arcsec,
    compute_paired_contrast,
    compute_xi_plus_budget_frac,
    decompose_color_knot_excess,
    fit_dcr_linear_model,
    fit_tile_affine,
    maunakea_refraction_arcsec_per_tanz,
    meridian_tan_z,
    predict_band_dcr_shift_arcsec,
    sample_empirical_centroid_offsets_px,
    score_paired_genshear,
    summarize_astrometric_residuals,
)


def test_centroid_residuals_ra_wrap_and_cos_dec() -> None:
    """RA wrapping across 0/360 deg and cos(Dec) projection are exact."""
    ra_ref = np.array([359.9999, 180.0])
    dec_ref = np.array([60.0, 0.0])
    # Shift East by +0.0002 deg in RA -> +0.0002 * cos(60)*3600 = +0.36"
    ra_ext = np.array([0.0001, 180.0001])
    dec_ext = np.array([60.0 + 0.05 / 3600.0, -0.02 / 3600.0])

    dx, dy = compute_centroid_residuals_arcsec(ra_ref, dec_ref, ra_ext, dec_ext)
    np.testing.assert_allclose(dx[0], 0.0002 * np.cos(np.radians(60.0)) * 3600.0, atol=1e-9)
    np.testing.assert_allclose(dx[1], 0.0001 * 3600.0, atol=1e-9)
    np.testing.assert_allclose(dy, [0.05, -0.02], atol=1e-9)


def test_per_tile_affine_recovers_translation_and_linear_gradient() -> None:
    """6-parameter affine fit recovers known WCS offset, scale, and rotation."""
    rng = np.random.default_rng(42)
    n = 400
    u0, v0 = 150.0, 65.0
    cos_d = np.cos(np.radians(v0))
    u_arcmin = rng.uniform(-15.0, 15.0, size=n)
    v_arcmin = rng.uniform(-15.0, 15.0, size=n)
    ra = u0 + u_arcmin / (60.0 * cos_d)
    dec = v0 + v_arcmin / 60.0

    # True affine distortion: shift + linear gradient + small noise + 2% outliers
    dx = 0.042 + 0.0015 * u_arcmin - 0.0008 * v_arcmin + rng.normal(0.0, 0.005, size=n)
    dy = -0.031 + 0.0006 * u_arcmin + 0.0012 * v_arcmin + rng.normal(0.0, 0.005, size=n)
    dx[:8] += 0.40  # outliers
    dy[:8] -= 0.35

    sol = fit_tile_affine("CFIS.test", ra, dec, dx, dy, mode="affine")
    assert sol.mode == "affine"
    dx_res, dy_res = apply_tile_affine(sol, ra[8:], dec[8:], dx[8:], dy[8:])
    st = summarize_astrometric_residuals(dx_res, dy_res)
    assert abs(st.med_x) < 0.002
    assert abs(st.med_y) < 0.002
    assert st.mad_1d < 0.007


def test_per_tile_affine_falls_back_to_shift_when_sparse() -> None:
    """Fewer than min_stars_affine falls back safely to constant translation."""
    ra = np.array([150.0, 150.01, 150.02, 150.03, 150.04])
    dec = np.array([65.0, 65.01, 65.02, 65.03, 65.04])
    dx = np.full(5, 0.035)
    dy = np.full(5, -0.020)
    sol = fit_tile_affine("sparse", ra, dec, dx, dy, mode="affine", min_stars_affine=12)
    assert sol.mode == "shift"
    assert sol.coeff_x == (pytest.approx(0.035), 0.0, 0.0)
    assert sol.coeff_y == (pytest.approx(-0.020), 0.0, 0.0)


def test_dcr_linear_fit_and_maunakea_dispersion_sign() -> None:
    """DCR fit recovers N-S slope with zero E-W leakage; Maunakea R0 decreases with lambda."""
    r_u = float(maunakea_refraction_arcsec_per_tanz(374.0))
    r_r = float(maunakea_refraction_arcsec_per_tanz(625.0))
    r_z = float(maunakea_refraction_arcsec_per_tanz(891.0))
    # At Maunakea (615 mbar), R0 ~ 36-38 arcsec/tanz, monotonically decreasing with wavelength
    assert 34.0 < r_z < r_r < r_u < 42.0

    # Space-based VIS has zero refraction shift
    shift_vis = predict_band_dcr_shift_arcsec("VIS", 10.0, tan_z=1.0, ref_band="VIS")
    assert float(shift_vis) == 0.0

    rng = np.random.default_rng(7)
    n = 5000
    color = rng.normal(0.9, 0.35, size=n)
    dec = rng.uniform(35.0, 78.0, size=n)
    tz = meridian_tan_z(dec)
    true_slope = -0.014  # arcsec / (mag * tan_z)
    dy = 0.003 + true_slope * (color - 0.9) * tz + rng.normal(0.0, 0.012, size=n)
    dx = rng.normal(0.0, 0.012, size=n)

    fit = fit_dcr_linear_model(color, tz, dx, dy, color_ref=0.9)
    assert abs(fit.slope_y - true_slope) < 3.0 * fit.slope_y_err
    assert abs(fit.slope_x) < 3.0 * fit.slope_x_err
    assert fit.rms_y_after < fit.rms_y_before


def test_color_knot_quadrature_decomposition() -> None:
    """Quadrature subtraction isolates intrinsic color-knot scatter."""
    rng = np.random.default_rng(123)
    sig_star = 0.015
    sig_phot = 0.020
    sig_ck_true = 0.030
    sig_tot = np.sqrt(sig_star**2 + sig_phot**2 + sig_ck_true**2)
    dx = rng.normal(0.0, sig_tot, size=20000)
    dy = rng.normal(0.0, sig_tot, size=20000)

    ck = decompose_color_knot_excess(dx, dy, sig_star, sig_star, sig_phot, clip_arcsec=1.0, use_mad=True)
    assert abs(ck.sigma_color_knot_1d - sig_ck_true) < 0.002


def test_sample_empirical_centroid_offsets_px_components() -> None:
    """Empirical offset sampler reproduces coherent DCR mean and anisotropic scatter."""
    rng = np.random.default_rng(99)
    n = 40000
    px_scale = 0.18577
    model = EmpiricalOffsetModel(
        name="test_dcr",
        tile_mu_sigma_x=0.0,
        tile_mu_sigma_y=0.0,
        global_mu_x=0.010,
        global_mu_y=-0.005,
        sigma_rand_x=0.020,
        sigma_rand_y=0.030,
        dcr_slope_y=-0.020,
        color_ref=1.0,
        fixed_dcr_y=0.015,
    )
    colors = np.full(n, 0.5)  # delta_c = -0.5 -> dcr = +0.010 * tz
    tz = np.full(n, 1.2)      # dcr = +0.012
    dx_px, dy_px = sample_empirical_centroid_offsets_px(
        model, n, px_scale, rng, colors=colors, tan_z=tz, tile_mu_x_arcsec=0.005, tile_mu_y_arcsec=-0.002
    )
    dx_arc = dx_px * px_scale
    dy_arc = dy_px * px_scale
    np.testing.assert_allclose(np.mean(dx_arc), 0.015, atol=0.001)
    # expected dy mean = -0.005 - 0.002 + 0.015 + (-0.020)*(-0.5)*1.2 = +0.020
    np.testing.assert_allclose(np.mean(dy_arc), 0.020, atol=0.001)
    np.testing.assert_allclose(np.std(dx_arc), 0.020, atol=0.001)
    np.testing.assert_allclose(np.std(dy_arc), 0.030, atol=0.001)


def test_score_paired_genshear_exact_identities() -> None:
    """Exact recovery of (m, c1, c2, alpha_psf = alpha_same + alpha_sel) and xi_+ budget."""
    rng = np.random.default_rng(11)
    n_pairs = 400
    n_obj = 2 * n_pairs
    pair_id = np.concatenate([np.arange(n_pairs), np.arange(n_pairs)])
    tile_id = np.concatenate([np.arange(n_pairs) % 10, np.arange(n_pairs) % 10])
    e1_psf = np.concatenate([rng.normal(0.0, 0.03, n_pairs)] * 2)
    e2_psf = np.concatenate([rng.normal(0.0, 0.03, n_pairs)] * 2)

    m_true, c1_true, c2_true, alpha_true, g_true = -0.025, -0.0018, 0.0004, -0.015, 0.02
    r11 = np.full(n_obj, 0.85)
    w = np.ones(n_obj)
    e1_int = np.concatenate([rng.normal(0.0, 0.25, n_pairs), np.zeros(n_pairs)])
    e1_int[n_pairs:] = -e1_int[:n_pairs]
    e2_int = np.concatenate([rng.normal(0.0, 0.25, n_pairs), np.zeros(n_pairs)])
    e2_int[n_pairs:] = -e2_int[:n_pairs]

    def _mk(e1, e2):
        return {"flags": np.zeros(n_obj, dtype=np.int32), "w": w, "e1": e1, "e2": e2, "Rw11": r11, "Rw22": r11}

    gs_gp = _mk(e1_int + r11 * ((1.0 + m_true) * g_true + c1_true), e2_int + r11 * c2_true)
    gs_gm = _mk(e1_int + r11 * (-(1.0 + m_true) * g_true + c1_true), e2_int + r11 * c2_true)
    gs_ep = _mk(e1_int + r11 * (alpha_true * e1_psf), e2_int + r11 * (alpha_true * e2_psf))
    gs_em = _mk(e1_int + r11 * (-alpha_true * e1_psf), e2_int + r11 * (-alpha_true * e2_psf))

    met = score_paired_genshear(gs_ep, gs_em, gs_gp, gs_gm, pair_id, tile_id, e1_psf, e2_psf, g_true=g_true)
    np.testing.assert_allclose(met.m, m_true, atol=1e-12)
    np.testing.assert_allclose(met.c1, c1_true, atol=1e-12)
    np.testing.assert_allclose(met.c2, c2_true, atol=1e-12)
    np.testing.assert_allclose(met.alpha_psf, alpha_true, atol=1e-12)
    np.testing.assert_allclose(met.alpha_psf, met.alpha_same + met.alpha_sel, atol=1e-14)

    # Contrast with itself is identically zero / unity
    c_self = compute_paired_contrast(met, met)
    assert c_self.delta_m == 0.0
    assert c_self.delta_c1 == 0.0
    assert c_self.delta_alpha == 0.0
    assert c_self.fom_ratio == pytest.approx(1.0)

    # xi_+ budget formula check
    b = compute_xi_plus_budget_frac(
        alpha_psf=-0.02,
        rho0_xip=np.array([1e-4]),
        rho1_xip=np.array([1e-8]),
        rho2_xip=np.array([1e-7]),
        xi_plus_fid=np.array([1e-5]),
    )
    # dxi_leak = 4e-4 * 1e-4 + 2*(-0.02)*1e-7 = 4e-8 - 4e-9 = 3.6e-8 -> 0.36% (> 0.30%)
    np.testing.assert_allclose(b["max_abs_frac_leakage_pct"], 0.36, atol=1e-9)
    assert b["passes_0p3_pct_leakage"] is False
