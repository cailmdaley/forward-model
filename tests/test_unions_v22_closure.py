"""Unit tests for River 1 Wave 18: Static-galaxy Recipe B registration fix &
unified UNIONS v2.2+ decoupled `genshear` stack closure.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.observe.unions_v22_closure import (
    B12_CHROMATIC_2COL_TOMO,
    DCR_SLOPE_MAS_PER_MAG_TANZ,
    GS_DC_DX2_ARCSEC_INV2,
    UNIONS_C_BUDGET,
    W16_SMOOTH_WEIGHT_PHI,
    W17_PSF_MODELS,
    additive_shear_from_coherent_offset_mas,
    chromatic_dT_over_T_2col_correction,
    chromatic_dT_over_T_true,
    clipped_huber_2d,
    compute_sheared_arm_metrics,
    compute_unions_fisher_s8_fom,
    decompose_nonlinear_cross_terms,
    evaluate_registration_budget,
    fit_linear_slope_ols,
    fit_recipe_b_registration,
    galactic_antapex_unit_vector,
    huber_location_1d,
    meridian_tan_z,
    project_antapex_2d,
    quadratic_smooth_weight_np,
    solar_reflex_dipole_model_mas,
)


def test_huber_location_robust_to_outliers() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(5.0, 2.0, size=200)
    x[:10] += 150.0  # 5% gross outliers
    loc, mad, se = huber_location_1d(x)
    assert abs(loc - 5.0) < 0.4
    assert 1.5 < mad < 2.6
    assert 0.05 < se < 0.35


def test_clipped_huber_2d_recovers_shift() -> None:
    rng = np.random.default_rng(7)
    dx = rng.normal(12.5, 4.0, size=150)
    dy = rng.normal(-8.2, 4.0, size=150)
    dx[:5] = 400.0
    dy[:5] = -350.0
    lx, ly, sx, sy, sex, sey, n_used = clipped_huber_2d(dx, dy)
    assert abs(lx - 12.5) < 0.8
    assert abs(ly + 8.2) < 0.8
    assert 130 <= n_used <= 150
    assert sex > 0.0 and sey > 0.0


def test_galactic_antapex_unit_vectors_orthonormal() -> None:
    ra = np.array([150.0, 210.0, 250.0, 30.0])
    dec = np.array([35.0, 45.0, 55.0, 20.0])
    u_pr, u_pd, u_or, u_od = galactic_antapex_unit_vector(ra, dec)
    assert np.allclose(u_pr**2 + u_pd**2, 1.0, atol=1e-12)
    assert np.allclose(u_or**2 + u_od**2, 1.0, atol=1e-12)
    assert np.allclose(u_pr * u_or + u_pd * u_od, 0.0, atol=1e-12)


def test_recipe_b_fix_a_removes_dcr_and_solar_reflex() -> None:
    rng = np.random.default_rng(101)
    n_tiles = 60
    dt_tiles = rng.uniform(1.0, 7.5, size=n_tiles)
    ra_t = rng.uniform(210.0, 260.0, size=n_tiles)
    dec_t = rng.uniform(45.0, 65.0, size=n_tiles)

    base_par, fixa_par, fixb_par = [], [], []
    base_orth, fixa_orth, fixb_orth = [], [], []
    for k in range(n_tiles):
        true_dx = rng.normal(0.0, 20.0)
        true_dy = rng.normal(0.0, 20.0)
        n_obj = 120
        ra_o = np.full(n_obj, ra_t[k])
        dec_o = np.full(n_obj, dec_t[k])
        # Stars suffer solar-reflex proper motion drift
        pm_x, pm_y = solar_reflex_dipole_model_mas(ra_o, dec_o, np.full(n_obj, dt_tiles[k]))
        s_dx = true_dx + pm_x + rng.normal(0.0, 12.0, size=n_obj)
        s_dy = true_dy + pm_y + rng.normal(0.0, 12.0, size=n_obj)
        # Static galaxies have zero proper motion, only linear DCR + scatter
        gr = rng.normal(0.85, 0.35, size=n_obj)
        dcr_y = DCR_SLOPE_MAS_PER_MAG_TANZ * (gr - 0.70) * meridian_tan_z(dec_o)
        g_dx = true_dx + rng.normal(0.0, 14.0, size=n_obj)
        g_dy = true_dy + dcr_y + rng.normal(0.0, 14.0, size=n_obj)

        sol_base = fit_recipe_b_registration(
            f"T{k}", s_dx, s_dy, mode="baseline_star_shift", dt_euclid_yr=float(dt_tiles[k])
        )
        sol_fa = fit_recipe_b_registration(
            f"T{k}", g_dx, g_dy, mode="fix_a_static_galaxy", dt_euclid_yr=float(dt_tiles[k]),
            dec_deg=dec_o, gr_color=gr, gr_ref=0.70,
        )
        sol_fb = fit_recipe_b_registration(
            f"T{k}", s_dx, s_dy, mode="fix_b_dipole_debiased_stars", dt_euclid_yr=float(dt_tiles[k]),
            ra_deg=ra_o, dec_deg=dec_o,
        )
        for sol, lp, lo in (
            (sol_base, base_par, base_orth),
            (sol_fa, fixa_par, fixa_orth),
            (sol_fb, fixb_par, fixb_orth),
        ):
            dp, do = project_antapex_2d(
                np.array([sol.dx_mas - true_dx]),
                np.array([sol.dy_mas - true_dy]),
                np.array([ra_t[k]]),
                np.array([dec_t[k]]),
            )
            lp.append(float(dp[0]))
            lo.append(float(do[0]))

    bud_base = evaluate_registration_budget(dt_tiles, np.array(base_par), np.array(base_orth))
    bud_fa = evaluate_registration_budget(dt_tiles, np.array(fixa_par), np.array(fixa_orth))
    bud_fb = evaluate_registration_budget(dt_tiles, np.array(fixb_par), np.array(fixb_orth))

    # Broken baseline exceeds UNIONS 3e-4 |dc| budget; both Fix A and Fix B collapse slope to null & pass!
    assert bud_base["par_vs_dt"]["slope"] > 3.0
    assert not bud_base["passes_c_budget_p95"]
    assert abs(bud_fa["par_vs_dt"]["slope"]) < 0.35
    assert bud_fa["passes_c_budget_median"] and bud_fa["passes_c_budget_p95"]
    assert abs(bud_fb["par_vs_dt"]["slope"]) < 0.35
    assert bud_fb["passes_c_budget_median"] and bud_fb["passes_c_budget_p95"]


def test_additive_shear_offset_scaling_matches_burst25() -> None:
    dc_med = additive_shear_from_coherent_offset_mas(16.1, GS_DC_DX2_ARCSEC_INV2)
    dc_p95 = additive_shear_from_coherent_offset_mas(28.1, GS_DC_DX2_ARCSEC_INV2)
    assert math.isclose(dc_med, 6.14e-4, rel_tol=0.05)
    assert math.isclose(dc_p95, 1.87e-3, rel_tol=0.05)
    assert dc_med > UNIONS_C_BUDGET and dc_p95 > 5.0 * UNIONS_C_BUDGET


def test_chromatic_2col_correction_and_smooth_weights() -> None:
    gr = np.array([0.5, 0.8, 1.2])
    ri = np.array([0.2, 0.4, 0.6])
    for b in ("S1", "S2", "S3", "S4"):
        corr = chromatic_dT_over_T_2col_correction(gr, ri, b)
        true_nonoise = chromatic_dT_over_T_true(gr, ri, b, rng=None)
        assert np.allclose(corr, true_nonoise)
        assert np.all(np.isfinite(corr))

    mag = np.array([21.5, 22.8, 24.1])
    s2n = np.array([45.0, 20.0, 12.0])
    tr = np.array([1.8, 1.0, 0.55])
    for est in ("gs_0.4_smooth", "mcal_0.707"):
        w = quadratic_smooth_weight_np(mag, s2n, tr, W16_SMOOTH_WEIGHT_PHI[est])
        assert np.all(np.isfinite(w)) and np.all(w > 0.0)
        # Brighter, higher-S/N, better-resolved galaxies get higher weight
        assert w[0] > w[2]


def test_sheared_arm_metrics_exact_zero_bias_on_noiseless_linear_response() -> None:
    rng = np.random.default_rng(123)
    n_pairs = 500
    e_amp = rng.uniform(0.05, 0.4, size=n_pairs)
    phi = rng.uniform(0.0, math.pi, size=n_pairs)
    e1_ns = np.empty(2 * n_pairs)
    e2_ns = np.empty(2 * n_pairs)
    e1_ns[0::2] = e_amp * np.cos(2 * phi)
    e1_ns[1::2] = -e1_ns[0::2]
    e2_ns[0::2] = e_amp * np.sin(2 * phi)
    e2_ns[1::2] = -e2_ns[0::2]

    r_true = 0.82
    g_step = 0.02
    e_psf_step = 0.02
    alpha_true = 0.015
    e1_1p = e1_ns + r_true * g_step
    e1_1m = e1_ns - r_true * g_step
    e1_pp = e1_ns + r_true * alpha_true * e_psf_step
    e1_pm = e1_ns - r_true * alpha_true * e_psf_step
    ones = np.ones(2 * n_pairs)
    sel = np.ones(2 * n_pairs, dtype=bool)

    met = compute_sheared_arm_metrics(
        e1_ns=e1_ns, e2_ns=e2_ns, e1_1p=e1_1p, e1_1m=e1_1m,
        e1_psf_p=e1_pp, e1_psf_m=e1_pm, r_gamma_ns=np.full(2 * n_pairs, r_true),
        sel_ns=sel, sel_1p=sel, sel_1m=sel, sel_psf_p=sel, sel_psf_m=sel,
        w_ns=ones, w_1p=ones, w_1m=ones, w_psf_p=ones, w_psf_m=ones,
        g_step=g_step, e_psf_step=e_psf_step,
    )
    assert abs(met["m"]) < 1e-12
    assert abs(met["c1"]) < 1e-12
    assert abs(met["c2"]) < 1e-12
    assert abs(met["alpha_psf"] - alpha_true) < 1e-12


def test_fisher_fom_monotonic_in_neff_and_cross_term_decomposition() -> None:
    f1 = compute_unions_fisher_s8_fom(
        np.array([0.8, 1.0, 1.0, 1.1]),
        np.array([0.24, 0.24, 0.23, 0.20]),
        np.array([0.75, 0.75, 0.72, 0.68]),
    )
    f2 = compute_unions_fisher_s8_fom(
        np.array([1.1, 1.3, 1.3, 1.5]),
        np.array([0.11, 0.11, 0.11, 0.10]),
        np.array([0.85, 0.85, 0.82, 0.80]),
    )
    assert f2["fom_s8_om"] > f1["fom_s8_om"]
    assert f2["sigma_s8"] < f1["sigma_s8"]

    ct = decompose_nonlinear_cross_terms(
        baseline={"m": 0.010, "c1": 6.0e-4},
        single_upgrades={
            "a": {"m": 0.006, "c1": 6.0e-4},
            "b": {"m": 0.008, "c1": 0.5e-4},
        },
        unified={"m": 0.0045, "c1": 0.4e-4},
        keys=("m", "c1"),
    )
    assert math.isclose(ct["m"]["nonlinear_cross_term"], 0.0005, abs_tol=1e-12)
    assert math.isclose(ct["c1"]["nonlinear_cross_term"], -0.1e-4, abs_tol=1e-12)


def test_w17_psf_models_present_and_static_beats_psfex() -> None:
    assert W17_PSF_MODELS["static_res_gp8_eb_cal"]["rms_e"] < W17_PSF_MODELS["psfex_tuned"]["rms_e"]
    assert W17_PSF_MODELS["static_res_gp8_eb_cal"]["rms_dT_over_T"] < W17_PSF_MODELS["psfex_tuned"]["rms_dT_over_T"]
    assert len(B12_CHROMATIC_2COL_TOMO) == 4
