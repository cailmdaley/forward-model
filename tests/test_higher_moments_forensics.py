"""Unit tests for higher-order MegaCam PSF 4th-moment kurtosis & spin-2/spin-4 forensics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.images.psf.higher_moments_forensics import (
    SIGN_CONVENTION_NOTE,
    build_matched_t_moffat_stamp,
    build_pure_m31_psf_stamp,
    compute_fisher_bias,
    evaluate_psfex_basis_stamp,
    fit_coadd_poly_psf_model,
    fit_moffat_beta_from_stamp,
    measure_adaptive_higher_moments,
    predict_coadd_poly_psf,
    propagate_higher_moments_to_tomo_bias,
    render_moffat_stamp,
    summarize_kurtosis_shear_slope,
    summarize_spin2_m31_additive_slope,
)


def _render_gaussian_stamp(
    sigma_arcsec: float,
    g1: float = 0.0,
    g2: float = 0.0,
    stamp_size: int = 51,
    pixel_scale: float = 0.18577,
    oversample: int = 5,
) -> np.ndarray:
    c = 0.5 * (stamp_size - 1)
    sub = (np.arange(oversample, dtype=np.float64) + 0.5) / oversample - 0.5
    coords = ((np.arange(stamp_size, dtype=np.float64) - c)[:, None] + sub[None, :]).ravel() * pixel_scale
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    inv_fac = 1.0 / math.sqrt(1.0 - g1 * g1 - g2 * g2)
    xs = inv_fac * ((1.0 - g1) * xx - g2 * yy)
    ys = inv_fac * (-g2 * xx + (1.0 + g1) * yy)
    r2 = (xs * xs + ys * ys) / (sigma_arcsec * sigma_arcsec)
    img = np.exp(-0.5 * r2).reshape(stamp_size, oversample, stamp_size, oversample).mean(axis=(1, 3))
    return img / float(np.sum(img))


def test_analytic_gaussian_exact_2nd_and_4th_moments() -> None:
    """Circular and sheared 2D Gaussians must give rho4=2.0, M40/T^2=0.5, M31=0, M22=0."""
    sigma = 0.34
    px = 0.18577
    # Pixel-convolved Gaussian has T_eff = 2 * sigma^2 + px^2 / 6 (top-hat pixel variance px^2/12 per axis)
    t_expected = 2.0 * sigma * sigma + (px * px) / 6.0
    st_circ = _render_gaussian_stamp(sigma_arcsec=sigma, g1=0.0, g2=0.0, pixel_scale=px)
    m0 = measure_adaptive_higher_moments(st_circ, pixel_scale=px)
    assert m0["converged"] == 1.0
    assert abs(m0["T"] - t_expected) / t_expected < 2e-3
    assert abs(m0["rho4"] - 2.0) < 2e-3
    assert abs(m0["m40_over_t2"] - 0.5) < 2e-3
    assert abs(m0["m31_1"]) < 1e-5
    assert abs(m0["m31_2"]) < 1e-5
    assert abs(m0["m22_1"]) < 2e-3
    assert abs(m0["m22_2"]) < 1e-5

    # Sheared Gaussian: whitened 4th moments rho4=2.0 and spin-2 M_31=0 identically
    st_ell = _render_gaussian_stamp(sigma_arcsec=sigma, g1=0.08, g2=-0.05, pixel_scale=px)
    me = measure_adaptive_higher_moments(st_ell, pixel_scale=px)
    assert me["converged"] == 1.0
    assert abs(me["g1"] - 0.08) < 3e-3
    assert abs(me["g2"] + 0.05) < 3e-3
    assert abs(me["rho4"] - 2.0) < 3e-3
    assert abs(me["m31_1"]) < 2e-3
    assert abs(me["m31_2"]) < 2e-3


def test_moffat_matched_t_kurtosis_monotonicity_and_beta_recovery() -> None:
    """Matched-T Moffat stamps must have |dT/T| < 1e-5 while rho4 decreases monotonically with beta."""
    target_t = 0.22
    betas = [2.5, 3.5, 6.0, 12.0]
    rho4s = []
    for beta in betas:
        st, _, m = build_matched_t_moffat_stamp(beta=beta, target_t_arcsec2=target_t)
        assert m["converged"] == 1.0
        assert abs(m["T"] - target_t) / target_t < 1e-5
        assert abs(m["e1"]) < 1e-6 and abs(m["e2"]) < 1e-6
        assert abs(m["m40_over_t2"] - 0.25 * m["rho4"]) < 1e-5
        rho4s.append(m["rho4"])
        if beta in (2.5, 3.5, 6.0):
            fit = fit_moffat_beta_from_stamp(st, pixel_scale=0.18577)
            assert abs(fit["beta"] - beta) < 0.05

    assert rho4s[0] > rho4s[1] > rho4s[2] > rho4s[3] > 2.0
    # Pixel-convolved Moffat beta=3.5 has rho4 ~ 2.1425 (slightly below no_pixel 2.149 due to platykurtic pixel)
    assert 2.135 < rho4s[1] < 2.155


def test_pure_m31_psf_zero_ellipticity_and_nonzero_spin2_4th_moment() -> None:
    """Pure M_31 PSF must cancel 2nd-moment e1, e2 to <1e-5 while carrying clean +/- M_31."""
    target_t = 0.22
    _, m_pos = build_pure_m31_psf_stamp(beta=3.5, target_t_arcsec2=target_t, core_shear=+0.08, angle_rad=0.0)
    _, m_neg = build_pure_m31_psf_stamp(beta=3.5, target_t_arcsec2=target_t, core_shear=-0.08, angle_rad=0.0)
    _, m_45 = build_pure_m31_psf_stamp(beta=3.5, target_t_arcsec2=target_t, core_shear=+0.08, angle_rad=math.pi / 4.0)

    for m in (m_pos, m_neg, m_45):
        assert m["converged"] == 1.0
        assert abs(m["T"] - target_t) / target_t < 5e-5
        assert abs(m["e1"]) < 1e-5
        assert abs(m["e2"]) < 1e-5

    assert abs(m_pos["m31_1"]) > 0.015
    assert abs(m_pos["m31_1"] + m_neg["m31_1"]) < 1e-4
    assert abs(m_pos["m31_2"]) < 1e-5
    assert abs(m_45["m31_2"] - m_pos["m31_1"]) < 2e-3
    assert abs(m_45["m31_1"]) < 1e-5


def test_coadd_poly_psf_model_and_psfex_basis_roundtrip() -> None:
    """2D polynomial coadd PSF model recovers spatially varying PSFEx basis stamps."""
    rng = np.random.default_rng(42)
    n_stars = 40
    xs = rng.uniform(0.0, 2000.0, size=n_stars)
    ys = rng.uniform(0.0, 2000.0, size=n_stars)
    stamps = []
    for x, y in zip(xs, ys):
        g1 = 0.02 * ((x - 1000.0) / 1000.0)
        g2 = -0.015 * ((y - 1000.0) / 1000.0)
        stamps.append(render_moffat_stamp(beta=3.5, rd_arcsec=0.33, stamp_size=31, g1=g1, g2=g2, oversample=3))
    stamps_arr = np.asarray(stamps)
    model = fit_coadd_poly_psf_model(stamps_arr, xs, ys, poldeg=2)
    pred = predict_coadd_poly_psf(model, 1500.0, 500.0)
    true_st = render_moffat_stamp(beta=3.5, rd_arcsec=0.33, stamp_size=31, g1=0.01, g2=0.0075, oversample=3)
    assert np.max(np.abs(pred - true_st)) < 1e-3

    # Direct evaluate_psfex_basis_stamp check with identity constant basis
    b = np.zeros((6, 11, 11), dtype=np.float64)
    b[0, 5, 5] = 1.0
    out = evaluate_psfex_basis_stamp(b, x=100.0, y=200.0, polzero1=100.0, polscal1=50.0, polzero2=200.0, polscal2=50.0)
    assert abs(out[5, 5] - 1.0) < 1e-12


def test_slope_estimators_sign_convention_and_fisher_propagation() -> None:
    """Verify kurtosis/M31 slope recovery, sign convention, and linear Fisher propagation."""
    assert "rho4_star - rho4_model" in SIGN_CONVENTION_NOTE
    dx = np.array([-0.04, -0.02, 0.0, 0.02, 0.04])
    m_vals = 0.001 + (-0.25) * dx + 0.5 * (1.2) * dx * dx
    m_errs = np.full_like(dx, 0.0005)
    fit = summarize_kurtosis_shear_slope(dx, m_vals, m_errs)
    assert abs(fit["slope"] - (-0.25)) < 1e-6
    assert abs(fit["curvature"] - 1.2) < 1e-6

    dm31 = np.array([-0.03, 0.0, 0.03])
    c_vals = 1e-4 + 0.15 * dm31
    c_fit = summarize_spin2_m31_additive_slope(dm31, c_vals, np.full_like(dm31, 1e-5))
    assert abs(c_fit["alpha_m31"] - 0.15) < 1e-6

    prop = propagate_higher_moments_to_tomo_bias(
        delta_m40_t2_survey=0.002,
        dm_d_m40_by_bin={"S1": -0.2, "S2": -0.3},
        xi_m31_theta=np.array([1e-5, 2e-6]),
        alpha_m31_by_bin={"S1": 0.1, "S2": 0.2},
    )
    assert abs(prop["dm_by_bin"]["S1"] - (-0.0004)) < 1e-12
    assert abs(prop["dxi_plus_m31"]["S1-S2"][0] - 2e-7) < 1e-15

    # Exact linear Fisher shift recovery: delta_d = J @ true_shift
    j = np.array([[1.0, 0.2], [0.0, 1.5], [0.5, -0.4]], dtype=np.float64)
    cinv = np.diag([100.0, 200.0, 150.0])
    true_shift = np.array([0.005, -0.003])
    res = compute_fisher_bias(j @ true_shift, j, cinv, ("S_8", "Omega_m"))
    assert abs(res["shifts"]["S_8"]["delta"] - 0.005) < 1e-12
    assert abs(res["shifts"]["Omega_m"]["delta"] - (-0.003)) < 1e-12
