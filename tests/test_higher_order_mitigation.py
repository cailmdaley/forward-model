"""Unit tests for River 1 Wave 22 higher-order PSF mitigation (`M_40` & spin-2 `M_31`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.images.psf.higher_order_mitigation import (
    MEGACAM_CCD_NX,
    MEGACAM_CCD_NY,
    MEGACAM_N_CCDS,
    PSF_BETA_SINGLE_EXP,
    StaticM31Template,
    build_seeing_mixture_coadd_psfs,
    compute_paired_crn_shear_bias,
    evaluate_m31_template_repeatability,
    fit_effective_moffat_beta,
    fit_predict_exposure_m31_gp_cv,
    fit_predict_exposure_m31_gp_holdout,
    measure_adaptive_higher_moments,
    propagate_m40_to_tomo_dm,
    render_moffat_stamp,
    zhang23_fisher_marginalization,
)


def test_adaptive_moments_gaussian_and_moffat_monotonicity() -> None:
    """Pure Gaussian gives exact rho4=2, M_40/T^2=0.5, M_31=0; Moffat kurtosis rises as beta drops."""
    n = 51
    ps = 0.18577
    c = 0.5 * (n - 1)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    sig_px = 2.2
    gauss = np.exp(-0.5 * ((xx - c) ** 2 + (yy - c) ** 2) / (sig_px ** 2))
    gauss /= gauss.sum()

    mg = measure_adaptive_higher_moments(gauss, pixel_scale=ps)
    assert mg["converged"] == 1.0
    assert abs(mg["rho4"] - 2.0) < 1e-4
    assert abs(mg["m40_over_t2"] - 0.5) < 1e-4
    assert abs(mg["m31_1"]) < 1e-10
    assert abs(mg["m31_2"]) < 1e-10

    m_heavy = measure_adaptive_higher_moments(render_moffat_stamp(0.75, beta=2.5), pixel_scale=ps)
    m_mid = measure_adaptive_higher_moments(render_moffat_stamp(0.75, beta=3.5), pixel_scale=ps)
    m_light = measure_adaptive_higher_moments(render_moffat_stamp(0.75, beta=6.0), pixel_scale=ps)
    assert m_heavy["m40_over_t2"] > m_mid["m40_over_t2"] > m_light["m40_over_t2"] > 0.5
    assert abs(m_mid["m31_1"]) < 1e-8 and abs(m_mid["m31_2"]) < 1e-8


def test_seeing_mixture_coadd_m40_and_swarp_stacking_cancellation() -> None:
    """Heterogeneous seeing mixture creates positive Delta M_40/T^2 vs single Moffat; SWarp stack cancels it."""
    iq = np.array([0.55, 0.65, 0.75, 0.85, 0.95])
    e1 = np.array([0.02, -0.01, 0.01, 0.03, -0.02])
    e2 = np.array([-0.01, 0.02, 0.00, -0.02, 0.01])
    w = np.array([0.30, 0.25, 0.20, 0.15, 0.10])

    out = build_seeing_mixture_coadd_psfs(iq, e1, e2, w, beta_true=PSF_BETA_SINGLE_EXP)
    res_single = out["residuals"]["single_moffat"]
    res_swarp = out["residuals"]["swarp_stacked"]
    res_naive = out["residuals"]["naive_unweighted"]

    # Single-Moffat coadd PSF matches 2nd moment T to <1e-5, yet misses positive wing kurtosis
    assert abs(res_single["delta_T_rel"]) < 1e-5
    assert res_single["delta_m40_t2"] > 0.0015

    # Effective Moffat beta of seeing-mixture coadd is strictly lower than single-exp 3.513
    beta_eff = fit_effective_moffat_beta(out["psf_true"])
    assert beta_eff < PSF_BETA_SINGLE_EXP - 0.15

    # Exact SWarp inverse-variance stacking cancels seeing-mixture kurtosis to machine precision
    assert abs(res_swarp["delta_m40_t2"]) < 1e-12
    assert abs(res_swarp["delta_T_rel"]) < 1e-12

    # Naive unweighted 1/N average has large 2nd-moment size error
    assert abs(res_naive["delta_T_rel"]) > 0.02


def test_static_m31_template_and_exposure_gp_out_of_sample_recovery() -> None:
    """40-CCD static M_31 template + per-exposure atmospheric GP recover synthetic signal out-of-sample."""
    rng = np.random.default_rng(42)
    n_stars = 8000
    ccd = rng.integers(0, MEGACAM_N_CCDS, size=n_stars)
    x_px = rng.uniform(0.0, MEGACAM_CCD_NX, size=n_stars)
    y_px = rng.uniform(0.0, MEGACAM_CCD_NY, size=n_stars)
    night = rng.integers(0, 20, size=n_stars)

    # True static 40-CCD pattern + white noise
    u = 2.0 * x_px / MEGACAM_CCD_NX - 1.0
    v = 2.0 * y_px / MEGACAM_CCD_NY - 1.0
    ccd_amp1 = rng.normal(0.0, 0.003, size=MEGACAM_N_CCDS)
    ccd_amp2 = rng.normal(0.0, 0.003, size=MEGACAM_N_CCDS)
    true1 = ccd_amp1[ccd] * (1.0 + 0.5 * u - 0.4 * v + 0.3 * u * v)
    true2 = ccd_amp2[ccd] * (1.0 - 0.3 * u + 0.6 * v - 0.2 * u * u)
    dm1 = true1 + rng.normal(0.0, 0.001, size=n_stars)
    dm2 = true2 + rng.normal(0.0, 0.001, size=n_stars)

    rep = evaluate_m31_template_repeatability(ccd, x_px, y_px, dm1, dm2, night < 10)
    assert rep["r_grid_m31_1"] > 0.90
    assert rep["r_grid_m31_2"] > 0.90
    assert rep["val_rms_after"] < 0.45 * rep["val_rms_before"]
    assert rep["val_var_explained_frac"] > 0.80

    # Per-exposure atmospheric GP recovers spatially smooth field strictly out-of-sample
    n_exp_stars = 120
    ra = 150.0 + rng.uniform(-0.4, 0.4, size=n_exp_stars)
    dec = 65.0 + rng.uniform(-0.4, 0.4, size=n_exp_stars)
    dx_am = (ra - 150.0) * math.cos(math.radians(65.0)) * 60.0
    dy_am = (dec - 65.0) * 60.0
    atm1 = 0.004 * np.sin(dx_am / 12.0) * np.cos(dy_am / 12.0)
    atm2 = 0.004 * np.cos(dx_am / 10.0)
    obs1 = atm1 + rng.normal(0.0, 0.001, size=n_exp_stars)
    obs2 = atm2 + rng.normal(0.0, 0.001, size=n_exp_stars)
    p1, p2 = fit_predict_exposure_m31_gp_cv(
        ra, dec, obs1, obs2, length_scale_arcmin=10.0, signal_var=1.6e-5, noise_var=1.0e-6
    )
    rms_pre = float(np.sqrt(np.mean(obs1 ** 2 + obs2 ** 2)))
    rms_post = float(np.sqrt(np.mean((obs1 - p1) ** 2 + (obs2 - p2) ** 2)))
    assert rms_post < 0.45 * rms_pre

    # Strict 70/30 holdout GP also recovers smooth field out-of-sample
    vm = np.arange(n_exp_stars) % 3 == 0
    ph1, ph2 = fit_predict_exposure_m31_gp_holdout(
        ra, dec, obs1, obs2, vm, length_scale_arcmin=10.0, signal_var=1.6e-5, noise_var=1.0e-6
    )
    rms_pre_h = float(np.sqrt(np.mean(obs1[vm] ** 2 + obs2[vm] ** 2)))
    rms_post_h = float(np.sqrt(np.mean((obs1[vm] - ph1) ** 2 + (obs2[vm] - ph2) ** 2)))
    assert rms_post_h < 0.50 * rms_pre_h


def test_zhang23_fisher_marginalization_cancels_in_span_bias_and_tracks_fom() -> None:
    """Zhang+23 marginalization eliminates in-span spin-2 M_31 bias and monotonically tracks FoM."""
    rng = np.random.default_rng(7)
    n_d = 40
    J = rng.normal(0.0, 1.0, size=(n_d, 4))
    icov = np.eye(n_d) * 100.0
    prior_prec = np.diag([0.0, 0.0, 1.0, 1.0])

    # Two templates: Delta M_31 auto and M_31^PSF x Delta M_31 cross
    t1 = np.exp(-np.linspace(0.0, 2.0, n_d))
    t2 = np.exp(-np.linspace(0.0, 1.0, n_d)) * 0.5
    T = np.column_stack([t1, t2])
    ddv_sys = 0.08 * t1 + 0.03 * t2

    base = zhang23_fisher_marginalization(J, icov, prior_prec, ddv_sys)
    marg_free = zhang23_fisher_marginalization(J, icov, prior_prec, ddv_sys, templates=T)
    marg_prior = zhang23_fisher_marginalization(
        J, icov, prior_prec, ddv_sys, templates=T, template_prior_sigmas=np.array([0.2, 0.2])
    )

    assert abs(base["delta_s8_over_sigma"]) > 0.1
    assert abs(marg_free["delta_s8_over_sigma"]) < 1e-10
    assert abs(marg_free["delta_om_over_sigma"]) < 1e-10
    assert marg_free["delta_chi2_post_marg"] < 1e-12
    assert 0.0 < marg_free["fom_ratio"] <= marg_prior["fom_ratio"] <= 1.0
    assert marg_free["sigma_s8_inflation"] >= marg_prior["sigma_s8_inflation"] >= 1.0


def test_paired_crn_bias_and_m40_propagation() -> None:
    """Exact paired 90-deg CRN estimator recovers known multiplicative and additive bias."""
    n = 400
    g_true = 0.02
    m_true = -0.015
    c_true = 0.0008
    r = np.full(n, 0.45)
    e_p = r * ((1.0 + m_true) * g_true + c_true)
    e_m = r * (-(1.0 + m_true) * g_true + c_true)
    res = compute_paired_crn_shear_bias(e_p, e_m, r, r, g_true=g_true)
    assert abs(res["m"] - m_true) < 1e-12
    assert abs(res["c"] - c_true) < 1e-12

    dm = propagate_m40_to_tomo_dm(0.002, {"S1": -2.15, "S2": -2.35})
    assert abs(dm["S1"] - (-0.0043)) < 1e-12
    assert abs(dm["S2"] - (-0.0047)) < 1e-12
