"""Unit tests for narcissus.observe.unions_red_blue_shear_split (Delta Burst 30)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from narcissus.observe.unions_red_blue_shear_split import (
    classify_red_vs_blue,
    compute_3x2pt_nla_tatt_fisher_bias,
    compute_chromatic_psf_dt_over_t,
    compute_differential_red_blue_calibration,
    decompose_delta_m_mechanisms,
    dr1_sersic_to_ellipticity_and_size,
    propagate_red_blue_ia_split_bias,
    summarize_red_blue_census,
)


def test_dr1_sersic_conversion_and_validity() -> None:
    r_maj = np.array([0.40, 0.50, -0.1, 0.30])
    q = np.array([1.0, 0.25, 0.5, 1.5])
    n_s = np.array([3.5, 1.0, 1.0, 1.0])
    out = dr1_sersic_to_ellipticity_and_size(r_maj, q, n_s)
    assert out["valid"].tolist() == [True, True, False, False]
    assert math.isclose(float(out["e_abs"][0]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(out["hlr_circ_arcsec"][0]), 0.40, rel_tol=1e-12)
    assert math.isclose(float(out["e_abs"][1]), 0.60, rel_tol=1e-12)
    assert math.isclose(float(out["hlr_circ_arcsec"][1]), 0.25, rel_tol=1e-12)


def test_classify_and_summarize_census() -> None:
    rng = np.random.default_rng(42)
    n_red, n_blue = 300, 700
    n_tot = n_red + n_blue

    gi = np.concatenate([rng.normal(1.85, 0.15, n_red), rng.normal(0.80, 0.20, n_blue)])
    gr = np.concatenate([rng.normal(1.20, 0.10, n_red), rng.normal(0.50, 0.12, n_blue)])
    ri = gi - gr
    ur_rest = np.concatenate([rng.normal(2.4, 0.2, n_red), rng.normal(1.2, 0.25, n_blue)])
    sersic_n = np.concatenate([rng.uniform(2.2, 4.5, n_red), rng.uniform(0.7, 1.8, n_blue)])
    hlr = np.concatenate([rng.uniform(0.20, 0.45, n_red), rng.uniform(0.30, 0.70, n_blue)])
    e_abs = np.concatenate([rng.uniform(0.05, 0.35, n_red), rng.uniform(0.10, 0.85, n_blue)])
    blend = np.concatenate([rng.random(n_red) < 0.35, rng.random(n_blue) < 0.20])

    cls = classify_red_vs_blue(g_minus_i=gi, rest_u_minus_r=ur_rest, sersic_n=sersic_n, gi_threshold=1.35)
    assert int(np.sum(cls["is_red_gi"])) > 280
    assert int(np.sum(cls["is_bulge"])) == n_red

    # Redder galaxies have smaller r-band PSF (more negative dT/T)
    dt_red = compute_chromatic_psf_dt_over_t(gr[:n_red], ri[:n_red], tomo_bin="S2", corrected=False)
    dt_blue = compute_chromatic_psf_dt_over_t(gr[n_red:], ri[n_red:], tomo_bin="S2", corrected=False)
    assert float(np.mean(dt_red)) < float(np.mean(dt_blue))
    dt_corr = compute_chromatic_psf_dt_over_t(gr, ri, tomo_bin="S2", corrected=True)
    assert np.allclose(dt_corr, 0.0)

    cen = summarize_red_blue_census(
        hlr_circ=hlr,
        sersic_n=sersic_n,
        e_abs=e_abs,
        blend_3arcsec=blend,
        g_minus_i=gi,
        g_minus_r=gr,
        r_minus_i=ri,
        rest_u_minus_r=ur_rest,
        tomo_bin="S2",
    )
    assert 0.25 < cen["f_red_gi"] < 0.35
    assert cen["delta_red_minus_blue"]["delta_blend_rate_3arcsec"] > 0.05
    assert cen["delta_red_minus_blue"]["delta_dt_over_t_uncorr"] < 0.0
    assert cen["delta_red_minus_blue"]["delta_sersic_n"] > 1.0


@pytest.mark.parametrize("estimator", ["gs_0.4_smooth", "mcal_0.707"])
def test_differential_calibration_recovery_and_decomposition(estimator: str) -> None:
    rng = np.random.default_rng(123)
    n_tiles = 10
    n_per_tile = 200
    n_tot = n_tiles * n_per_tile
    tile_id = np.repeat(np.arange(n_tiles), n_per_tile)
    is_red = np.tile(np.array([True, True, False, False] * (n_per_tile // 4)), n_tiles)

    # Exact 90-deg pairs with known m_red = +0.025, m_blue = -0.010 -> Delta m = +0.035
    g_step = 0.02
    r_true = np.where(is_red, 0.70, 0.80)
    m_true = np.where(is_red, 0.025, -0.010)
    c_true = np.where(is_red, 0.002, -0.001)

    # 90-deg paired intrinsic shape cancels in mean
    e_pair = rng.normal(0.0, 0.25, size=n_tot // 2)
    e1_int = np.empty(n_tot, dtype=np.float64)
    e1_int[0::2] = e_pair
    e1_int[1::2] = -e_pair
    e2_int = rng.normal(0.0, 0.25, size=n_tot)

    e1_ns = e1_int + r_true * c_true
    e1_1p = e1_ns + r_true * (1.0 + m_true) * g_step
    e1_1m = e1_ns - r_true * (1.0 + m_true) * g_step

    if estimator == "gs_0.4_smooth":
        w = np.ones(n_tot, dtype=np.float64)
        data = {
            "is_red": is_red,
            "tile_id": tile_id,
            "e1_ns": e1_ns,
            "e2_ns": e2_int,
            "e1_1p": e1_1p,
            "e1_1m": e1_1m,
            "w_ns": w,
            "w_1p": w,
            "w_1m": w,
            "r_shear_ns": r_true,
            "rw_ns": w * r_true,
        }
    else:
        sel = np.ones(n_tot, dtype=bool)
        data = {
            "is_red": is_red,
            "tile_id": tile_id,
            "e1_ns": e1_ns,
            "e2_ns": e2_int,
            "e1_1p": e1_1p,
            "e1_1m": e1_1m,
            "sel_ns": sel,
            "sel_1p": sel,
            "sel_1m": sel,
            "r_gamma_ns": r_true,
            "sel_mcal_1p": sel,
            "sel_mcal_1m": sel,
            "sel_mcal_2p": sel,
            "sel_mcal_2m": sel,
        }

    res = compute_differential_red_blue_calibration(data, estimator=estimator, g_step=g_step)
    assert math.isclose(res["m_red"], 0.025, abs_tol=1e-4)
    assert math.isclose(res["m_blue"], -0.010, abs_tol=1e-4)
    assert math.isclose(res["delta_m_red_blue"], 0.035, abs_tol=1e-4)
    assert math.isclose(res["delta_c_red_blue"], 0.003, abs_tol=1e-4)

    # Check exact additivity of decomposition
    arm_morph = {"delta_m_red_blue": 0.010, "_jk_dm": [0.010] * n_tiles}
    arm_mc = {"delta_m_red_blue": 0.022, "_jk_dm": [0.022] * n_tiles}
    arm_fu = {"delta_m_red_blue": 0.035, "_jk_dm": [0.035] * n_tiles}
    arm_fc = {"delta_m_red_blue": 0.024, "_jk_dm": [0.024] * n_tiles}
    dec = decompose_delta_m_mechanisms(
        morph_only=arm_morph,
        morph_plus_chrom_uncorr=arm_mc,
        full_uncorr=arm_fu,
        full_2col_corr=arm_fc,
    )
    assert math.isclose(
        dec["delta_m_morph"] + dec["delta_m_chrom_uncorr"] + dec["delta_m_blend"],
        dec["delta_m_total_uncorr"],
        abs_tol=1e-12,
    )
    assert math.isclose(dec["delta_m_chrom_uncorr"], 0.012, abs_tol=1e-12)
    assert math.isclose(dec["delta_m_blend"], 0.013, abs_tol=1e-12)
    assert math.isclose(dec["delta_m_chrom_2col_resid"], 0.001, abs_tol=1e-12)


def test_ia_split_and_3x2pt_fisher_zero_and_nonzero() -> None:
    f_red = [0.28, 0.30, 0.26, 0.20]

    # Exact zero bias when Delta m = 0
    ia_zero = propagate_red_blue_ia_split_bias([0.0, 0.0, 0.0, 0.0], f_red)
    assert math.isclose(ia_zero["spurious_delta_s8_red_minus_blue"], 0.0, abs_tol=1e-12)
    assert math.isclose(ia_zero["spurious_blue_a_ia_fixed_cosmo"], 0.0, abs_tol=1e-12)

    f3_zero = compute_3x2pt_nla_tatt_fisher_bias([0.0, 0.0, 0.0, 0.0], f_red)
    assert math.isclose(f3_zero["NLA"]["combined"]["delta_s8_over_sigma"], 0.0, abs_tol=1e-12)
    assert math.isclose(f3_zero["TATT"]["combined"]["delta_s8_over_sigma"], 0.0, abs_tol=1e-12)

    # Nonzero Delta m = +0.03 induces measurable spurious red-blue S8 split and 3x2pt shifts
    ia_nz = propagate_red_blue_ia_split_bias([0.03, 0.03, 0.03, 0.03], f_red)
    assert ia_nz["spurious_delta_s8_red_minus_blue"] > 0.005
    assert math.isfinite(ia_nz["spurious_blue_a_ia_fixed_cosmo_over_sigma"])

    f3_nz = compute_3x2pt_nla_tatt_fisher_bias([0.03, 0.03, 0.03, 0.03], f_red)
    assert f3_nz["NLA"]["sigma_s8"] > 0.0
    assert f3_nz["TATT"]["sigma_s8"] >= f3_nz["NLA"]["sigma_s8"] * 0.95
    assert math.isfinite(f3_nz["TATT"]["sigma_a2"]) and f3_nz["TATT"]["sigma_a2"] > 0.0
    assert math.isfinite(f3_nz["NLA"]["combined"]["delta_s8_over_sigma"])
    assert math.isfinite(f3_nz["TATT"]["combined"]["delta_a1_over_sigma"])
    assert math.isfinite(f3_nz["TATT"]["combined"]["delta_a2_over_sigma"])
